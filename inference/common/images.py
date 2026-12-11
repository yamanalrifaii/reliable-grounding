"""Extract U-MRG-14K test images from the parquet shards into an on-disk PNG cache.

The released parquet stores each image as PNG bytes in
``images[0].bytes`` (all 2,480 test images are RGB, 840x840, R=G=B). The cache
writes those bytes **verbatim** (no decode/re-encode), so a model sees exactly
the pixels that ``datasets.load_dataset("zzzyzh/U_MRG_14k")`` would decode.

* ``pyarrow`` is imported lazily and only needed when a cache miss has to be
  extracted. To keep pyarrow out of a model environment, fill the cache once
  on a machine that has it and copy the directory::

      python -m inference.common.images --cache-dir cache/images_released-grey
      rsync -a cache/images_released-grey/ gpu:reliable-grounding/cache/images_released-grey/

  then run the adapter with ``--image-cache`` pointing at the copy.
* A miss reads the item's 100-row row group (~15 MB) and keeps the last few
  groups in memory, so a pass in ``row_idx`` order (what the item loader
  returns, also per shard) costs about 25 row-group reads. Only the requested
  items are written to disk.
* Every extraction checks ``extra_info.id`` of the addressed row against the
  item's ``item_id`` and raises :class:`ItemMismatchError` on disagreement.
* Files are written atomically (temp file + ``os.replace``), so concurrent
  shards can share one cache directory.
* Cache file names are ``<item_id_safe>__<sha1(item_id)[:8]>.png``
  (:func:`naming.cache_filename`); the cache is internal, not part of the
  prediction schema.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from PIL import Image

from . import paths
from .items import Item
from .naming import cache_filename

log = logging.getLogger(__name__)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ItemMismatchError(RuntimeError):
    """The parquet row addressed by an item does not carry that item's id."""


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=path.suffix, dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _as_png_bytes(raw: bytes) -> bytes:
    """Return ``raw`` if it is a PNG, else losslessly re-encode it as PNG."""
    if raw[:8] == PNG_SIGNATURE:
        return raw
    with Image.open(io.BytesIO(raw)) as img:
        img.load()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


class ParquetSource:
    """Row-group reader for the U-MRG-14K parquet shards (lazy ``pyarrow``).

    Keeps the ``keep_groups`` most recently read row groups in memory
    (about 15 MB each for U-MRG test). ``group_reads`` counts parquet reads.
    """

    def __init__(self, parquet_dir: Union[str, Path, None] = None, *, keep_groups: int = 2) -> None:
        self.parquet_dir = Path(parquet_dir) if parquet_dir is not None else paths.parquet_dir()
        self._files: Dict[str, Any] = {}
        self._offsets: Dict[str, List[int]] = {}
        self._groups: "OrderedDict[Tuple[str, int], List[Tuple[int, str, bytes]]]" = OrderedDict()
        self.keep_groups = max(0, keep_groups)
        self.group_reads = 0

    def _file(self, name: str) -> Any:
        if name not in self._files:
            if os.path.basename(name) != name:
                raise ValueError(f"parquet_file must be a basename, got {name!r}")
            import pyarrow.parquet as pq  # lazy: heavy and not needed on a cache hit

            path = self.parquet_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"{path} not found (set UMRG_PARQUET_DIR or --parquet-dir)")
            pf = pq.ParquetFile(str(path))
            starts, total = [], 0
            for i in range(pf.metadata.num_row_groups):
                starts.append(total)
                total += pf.metadata.row_group(i).num_rows
            starts.append(total)
            self._files[name] = pf
            self._offsets[name] = starts
        return self._files[name]

    def num_rows(self, name: str) -> int:
        self._file(name)
        return self._offsets[name][-1]

    def locate(self, name: str, row: int) -> Tuple[int, int]:
        """``(row_group_index, offset_within_group)`` of file-level row ``row``."""
        self._file(name)
        starts = self._offsets[name]
        if not 0 <= row < starts[-1]:
            raise IndexError(f"row {row} out of range for {name} ({starts[-1]} rows)")
        lo, hi = 0, len(starts) - 1
        while hi - lo > 1:  # binary search: starts[lo] <= row < starts[hi]
            mid = (lo + hi) // 2
            if starts[mid] <= row:
                lo = mid
            else:
                hi = mid
        return lo, row - starts[lo]

    def read_group_images(self, name: str, group: int) -> List[Tuple[int, str, bytes]]:
        """All ``(file_row, item_id, image_bytes)`` of one row group (memoised, LRU)."""
        key = (name, group)
        if key in self._groups:
            self._groups.move_to_end(key)
            return self._groups[key]
        pf = self._file(name)
        table = pf.read_row_group(group, columns=["images", "extra_info"])
        self.group_reads += 1
        images = table.column("images").to_pylist()
        infos = table.column("extra_info").to_pylist()
        start = self._offsets[name][group]
        out = []
        for k, (imgs, info) in enumerate(zip(images, infos)):
            if not imgs:
                raise ValueError(f"{name} row {start + k}: no image")
            out.append((start + k, str(info["id"]), imgs[0]["bytes"]))
        if self.keep_groups:
            self._groups[key] = out
            while len(self._groups) > self.keep_groups:
                self._groups.popitem(last=False)
        return out


class ImageCache:
    """On-disk PNG cache of the released test images.

    Args:
        cache_dir: cache directory (created on demand). Default
            :func:`paths.image_cache_dir`.
        parquet_dir: parquet shard directory used on a miss. Default
            :func:`paths.parquet_dir`.
        extract: if ``False``, a miss raises ``FileNotFoundError`` instead of
            reading the parquet (use in model environments without pyarrow,
            or to point at a pre-rendered image variant such as
            ``colour-restored`` that must not silently fall back to grey).
    """

    def __init__(
        self,
        cache_dir: Union[str, Path, None] = None,
        parquet_dir: Union[str, Path, None] = None,
        *,
        extract: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else paths.image_cache_dir()
        self.extract = extract
        self._source: Optional[ParquetSource] = None
        self._parquet_dir = parquet_dir

    @property
    def source(self) -> ParquetSource:
        if self._source is None:
            self._source = ParquetSource(self._parquet_dir)
        return self._source

    def cached_path(self, item_id: str) -> Path:
        """Where ``item_id``'s PNG lives in the cache (may not exist yet)."""
        return self.cache_dir / cache_filename(item_id)

    def path(self, item: Item) -> Path:
        """Path of the item's cached PNG, extracting it from the parquet on a miss."""
        dst = self.cached_path(item["item_id"])
        if dst.exists():
            return dst
        if not self.extract:
            raise FileNotFoundError(f"{dst} not in image cache and extraction is disabled")
        self._verify_and_extract([item])
        return dst

    def load(self, item: Item, mode: Optional[str] = None) -> Image.Image:
        """Open the item's image (fully loaded). ``mode`` (e.g. ``"RGB"``) converts it.

        The default returns the stored mode (RGB for U-MRG test), matching
        what ``datasets`` returns before any model-specific ``convert``.
        """
        with Image.open(self.path(item)) as img:
            img.load()
            return img.convert(mode) if mode else img.copy()

    def _verify_and_extract(self, items: Iterable[Item], *, overwrite: bool = False) -> int:
        by_group: Dict[Tuple[str, int], List[Tuple[int, Item]]] = {}
        for it in items:
            group, offset = self.source.locate(it["parquet_file"], int(it["parquet_row"]))
            by_group.setdefault((it["parquet_file"], group), []).append((offset, it))
        written = 0
        for (pfile, group), members in sorted(by_group.items()):
            rows = self.source.read_group_images(pfile, group)
            for offset, it in members:
                _, found, raw = rows[offset]
                if found != it["item_id"]:
                    raise ItemMismatchError(
                        f"{pfile} row {it['parquet_row']} has id {found!r}, item says {it['item_id']!r}"
                    )
                dst = self.cached_path(found)
                if overwrite or not dst.exists():
                    _atomic_write_bytes(dst, _as_png_bytes(raw))
                    written += 1
        return written

    def prefetch(self, items: Iterable[Item], *, overwrite: bool = False) -> int:
        """Make sure every item is cached; returns the number of files written.

        Reads only the row groups that contain a missing item (or all of them
        with ``overwrite=True``), verifying ids as it goes.
        """
        todo = [it for it in items if overwrite or not self.cached_path(it["item_id"]).exists()]
        if not todo:
            return 0
        if not self.extract:
            raise FileNotFoundError(f"{len(todo)} items missing from {self.cache_dir} and extraction is disabled")
        return self._verify_and_extract(todo, overwrite=overwrite)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI: fill the image cache for (a selection of) the benchmark items."""
    from .items import load_items

    ap = argparse.ArgumentParser(prog="python -m inference.common.images", description=main.__doc__)
    ap.add_argument("--items", default=None, help="items.jsonl (default: RG_ITEMS_PATH or benchmark/items.jsonl)")
    ap.add_argument("--cache-dir", default=None, help="cache directory (default: RG_IMAGE_CACHE)")
    ap.add_argument("--parquet-dir", default=None, help="parquet shard directory (default: UMRG_PARQUET_DIR)")
    ap.add_argument("--subset", default=None)
    ap.add_argument("--modality", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true", help="re-extract files that already exist")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    items = load_items(args.items, subset=args.subset, modality=args.modality, limit=args.limit)
    cache = ImageCache(args.cache_dir, args.parquet_dir)
    n = cache.prefetch(items, overwrite=args.overwrite)
    print(f"{len(items)} items; wrote {n} files to {cache.cache_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
