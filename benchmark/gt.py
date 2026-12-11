"""Ground-truth masks and images of the U-MRG-14K test split, read from the released parquet shards.

The package redistributes no images or masks. They are read on demand from the two HF parquet
shards (``zzzyzh/U_MRG_14k``, ``data/test-0000{0,1}-of-00002.parquet``) in the directory named by
the environment variable ``UMRG_PARQUET_DIR`` (default: :data:`DEFAULT_PARQUET_DIR`, the project's
persistent copy ``data/umrg14k/parquet``). The variable is read at call time, so it can be changed
between calls.

Each item is located through ``items.jsonl`` (``parquet_file``, ``parquet_row``). Reads go one
parquet row group (100 rows) and one column at a time. Mask bytes of every row group, the last two
image row groups and the last 128 decoded masks are cached in memory (:func:`clear_cache` empties
the caches).

Conventions:

- A GT mask is ``masks[0]`` of the row, an 8-bit greyscale PNG with values {0, 255}; foreground is
  ``value > 127``. This matches MedReasoner, which scores against ``np.array(masks[0]) / 255.0``
  (``eval/statistic.py`` L186, L195 at commit 920fc2cf).
- An image is ``images[0]`` of the row, returned as an RGB PIL image (all 2,480 are R=G=B grey).
"""
from __future__ import annotations

import io
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from benchmark.items import IMAGE_SIZE, ITEMS_PATH, PROJECT_ROOT, items_by_id

DEFAULT_PARQUET_DIR: Path = PROJECT_ROOT / "data" / "umrg14k" / "parquet"
"""Persistent copy of the two test shards (``<project>/data/umrg14k/parquet``), used when
``$UMRG_PARQUET_DIR`` is unset or empty."""
PARQUET_DIR_ENV: str = "UMRG_PARQUET_DIR"
TEST_SHARD_GLOB: str = "test-*-of-*.parquet"

__all__ = [
    "DEFAULT_PARQUET_DIR",
    "PARQUET_DIR_ENV",
    "clear_cache",
    "decode_mask_png",
    "load_gt_mask",
    "load_image",
    "parquet_dir",
    "test_shards",
]


def parquet_dir() -> Path:
    """Directory holding the U-MRG test parquet shards (``$UMRG_PARQUET_DIR`` or the default)."""
    return Path(os.environ.get(PARQUET_DIR_ENV) or DEFAULT_PARQUET_DIR)


def test_shards(directory: str | Path | None = None) -> list[Path]:
    """Sorted test shards; global ``row_idx`` runs through them in this order."""
    d = Path(directory) if directory is not None else parquet_dir()
    shards = sorted(d.glob(TEST_SHARD_GLOB))
    if not shards:
        raise FileNotFoundError(
            f"no U-MRG test parquet shards ({TEST_SHARD_GLOB}) in {d}; set ${PARQUET_DIR_ENV}"
        )
    return shards


def decode_mask_png(data: bytes) -> np.ndarray:
    """Decode a U-MRG mask PNG to a boolean ``(H, W)`` array (foreground = value > 127).

    Raises ``ValueError`` if the PNG is not single-channel 8-bit or holds values other than
    {0, 255}; every released test mask satisfies both (audit, 2,480/2,480).
    """
    with Image.open(io.BytesIO(data)) as im:
        if im.mode not in ("L", "1"):
            raise ValueError(f"GT mask must be mode L or 1, got {im.mode}")
        arr = np.asarray(im)
    if arr.dtype == bool:
        return arr.copy()
    if not np.isin(arr, (0, 255)).all():
        raise ValueError("GT mask holds values other than {0, 255}")
    return arr > 127


@lru_cache(maxsize=8)
def _row_group_offsets(path: str) -> tuple[int, ...]:
    """Cumulative first-row index of each row group of a shard."""
    meta = pq.ParquetFile(path).metadata
    starts, acc = [], 0
    for i in range(meta.num_row_groups):
        starts.append(acc)
        acc += meta.row_group(i).num_rows
    starts.append(acc)
    return tuple(starts)


def _read_row_group_column(path: str, row_group: int, column: str) -> tuple[bytes, ...]:
    """PNG bytes of ``column[0]`` (``images`` or ``masks``) for every row of one row group."""
    table = pq.ParquetFile(path).read_row_group(row_group, columns=[column])
    return tuple(cell[0]["bytes"] for cell in table.column(column).to_pylist())


@lru_cache(maxsize=32)
def _row_group_masks(path: str, row_group: int) -> tuple[bytes, ...]:
    # mask PNGs are small (~4 MB for all 2,480), so every row group fits in this cache
    return _read_row_group_column(path, row_group, "masks")


@lru_cache(maxsize=2)
def _row_group_images(path: str, row_group: int) -> tuple[bytes, ...]:
    # image PNGs are ~15 MB per 100-row group; keep only the last two groups
    return _read_row_group_column(path, row_group, "images")


def _cell_bytes(item_id: str, column: str) -> bytes:
    item = items_by_id(ITEMS_PATH).get(item_id)
    if item is None:
        raise KeyError(f"unknown item_id {item_id!r} (not in {ITEMS_PATH.name})")
    path = parquet_dir() / item["parquet_file"]
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; set ${PARQUET_DIR_ENV}")
    row = int(item["parquet_row"])
    starts = _row_group_offsets(str(path))
    rg = int(np.searchsorted(starts, row, side="right")) - 1
    if not 0 <= rg < len(starts) - 1:
        raise IndexError(f"row {row} outside {path.name}")
    reader = _row_group_masks if column == "masks" else _row_group_images
    return reader(str(path), rg)[row - starts[rg]]


@lru_cache(maxsize=128)
def _gt_mask_cached(item_id: str, directory: str) -> np.ndarray:
    del directory  # cache key only: a different $UMRG_PARQUET_DIR must not hit stale entries
    mask = decode_mask_png(_cell_bytes(item_id, "masks"))
    if mask.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"{item_id}: GT mask shape {mask.shape} != {(IMAGE_SIZE, IMAGE_SIZE)}")
    mask.flags.writeable = False
    return mask


def load_gt_mask(item_id: str) -> np.ndarray:
    """GT mask of ``item_id`` as a read-only boolean ``(840, 840)`` array (cached).

    Copy it (``mask.copy()``) before modifying it.
    """
    return _gt_mask_cached(item_id, str(parquet_dir()))


def load_image(item_id: str) -> Image.Image:
    """Image of ``item_id`` as a fresh RGB ``PIL.Image`` (840 x 840; PNG bytes are cached)."""
    with Image.open(io.BytesIO(_cell_bytes(item_id, "images"))) as im:
        return im.convert("RGB")


def clear_cache() -> None:
    """Drop all cached row groups, masks and the parquet row-group index."""
    _gt_mask_cached.cache_clear()
    _row_group_masks.cache_clear()
    _row_group_images.cache_clear()
    _row_group_offsets.cache_clear()
