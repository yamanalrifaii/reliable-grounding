"""Load and filter ``benchmark/items.jsonl``.

One JSON object per U-MRG-14K test item (2,480 lines, sorted by ``row_idx``).
The fields this module relies on are ``item_id``, ``row_idx``,
``parquet_file``, ``parquet_row`` and ``modality``; everything else in the
spec is passed through untouched (see :class:`Item`).

Selection pipeline (:func:`select_items`), applied in this order so that the
union of all shards is always the same global selection:

1. ``subset``   - boolean-flag expression, e.g. ``"clean_shared_strict"``,
                  ``"!umrg_train_same_volume,mis_scaled"`` or ``"@ids.txt"``.
2. ``modality`` - exact (case-insensitive) ``modality`` values.
3. ``group6``   - calibration cells (``CT``, ``MRI``, ``XR+MG``,
                  ``ENDO+DERM+FUNDUS+OCT``, ``PATH``, ``US``).
4. ``sample``   - deterministic random subset of that size (seeded), kept in
                  ``row_idx`` order.
5. ``limit``    - first N items.
6. ``shard``    - ``(i, N)``: every N-th item starting at i (round-robin, so
                  shards are balanced across modalities).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:  # Python >= 3.8
    from typing import TypedDict
except ImportError:  # pragma: no cover
    TypedDict = dict  # type: ignore[misc,assignment]

from . import paths


class Item(TypedDict, total=False):
    """One benchmark item (``benchmark/items.jsonl`` spec). Plain ``dict`` at runtime."""

    item_id: str
    row_idx: int
    parquet_file: str
    parquet_row: int
    modality: str
    group6: str
    supercategory: str
    category: str
    source_family: str
    source_dataset: str
    volume_group: str
    health: Optional[str]
    query: str
    prompt_medreasoner: str
    gt_box: List[float]
    gt_points: List[List[float]]
    gt_box_released: List[float]
    gt_points_released: List[List[float]]
    mis_scaled: bool
    scale_factor: Optional[List[float]]
    umrg_train_same_volume: bool
    mecovqa_same_volume: bool
    mecovqa_exact_image: bool
    lingshu_source_dataset: bool
    unibiomed_dataset_exposed: bool
    biomedparse_split_unverified: bool
    clean_MedReasoner: bool
    clean_MedPLIB: bool
    clean_BiomedParse: bool
    clean_UniBiomed: bool
    clean_shared_strict: bool


REQUIRED_KEYS: Tuple[str, ...] = ("item_id", "row_idx", "parquet_file", "parquet_row", "modality")

#: Boolean flags listed in the items.jsonl spec (usable as ``subset`` terms).
FLAG_KEYS: Tuple[str, ...] = (
    "mis_scaled",
    "umrg_train_same_volume",
    "mecovqa_same_volume",
    "mecovqa_exact_image",
    "lingshu_source_dataset",
    "unibiomed_dataset_exposed",
    "biomedparse_split_unverified",
    "clean_MedReasoner",
    "clean_MedPLIB",
    "clean_BiomedParse",
    "clean_UniBiomed",
    "clean_shared_strict",
)

#: The six calibration cells.
GROUP6: Tuple[str, ...] = ("CT", "MRI", "XR+MG", "ENDO+DERM+FUNDUS+OCT", "PATH", "US")

#: ``modality`` (as spelled in U-MRG ``extra_info.modal``) -> ``group6``.
MODALITY_TO_GROUP6: Dict[str, str] = {
    "CT": "CT",
    "MRI": "MRI",
    "X-ray": "XR+MG",
    "Digital Mammography": "XR+MG",
    "Endoscopy": "ENDO+DERM+FUNDUS+OCT",
    "Dermoscopy": "ENDO+DERM+FUNDUS+OCT",
    "Fundus": "ENDO+DERM+FUNDUS+OCT",
    "OCT": "ENDO+DERM+FUNDUS+OCT",
    "Pathology": "PATH",
    "Ultrasound": "US",
}

ShardSpec = Tuple[int, int]
StrList = Union[str, Sequence[str], None]


def group6_of(item: Item) -> str:
    """``item['group6']`` if present, else derived from ``modality``."""
    g = item.get("group6")
    if g:
        return str(g)
    try:
        return MODALITY_TO_GROUP6[str(item["modality"])]
    except KeyError:
        raise KeyError(f"no group6 for modality {item.get('modality')!r}") from None


def read_items(path: Union[str, Path, None] = None) -> List[Item]:
    """Read and validate all items, sorted by ``row_idx``.

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: a line is not a JSON object, lacks a required key, or an
            ``item_id`` is duplicated.
    """
    p = Path(path) if path is not None else paths.items_path()
    items: List[Item] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{lineno}: invalid JSON ({exc})") from None
            if not isinstance(obj, dict):
                raise ValueError(f"{p}:{lineno}: expected a JSON object")
            missing = [k for k in REQUIRED_KEYS if k not in obj]
            if missing:
                raise ValueError(f"{p}:{lineno}: missing keys {missing}")
            items.append(obj)  # type: ignore[arg-type]
    items.sort(key=lambda it: int(it["row_idx"]))
    seen: set = set()
    for it in items:
        if it["item_id"] in seen:
            raise ValueError(f"{p}: duplicate item_id {it['item_id']!r}")
        seen.add(it["item_id"])
    return items


def _split_list(value: StrList) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def _read_id_file(path: Path) -> List[str]:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(line)
    return ids


def _subset_predicate(spec: str, items: Sequence[Item]):
    """Compile a subset expression into ``predicate(item) -> bool``.

    Grammar: comma-separated terms, all of which must hold (AND). A term is
    ``all`` / ``full`` (no-op), ``<flag>``, ``!<flag>`` (negation), or
    ``@<path>`` (item ids listed one per line in a text file, ``#`` comments).
    ``<flag>`` is any key whose value is a bool (or 0/1) in the items.
    """
    terms = _split_list(spec)
    known = set(FLAG_KEYS)
    for it in items[:50]:
        known.update(k for k, v in it.items() if isinstance(v, bool))
    checks = []
    for term in terms:
        if term.lower() in ("all", "full"):
            continue
        if term.startswith("@"):
            ids = set(_read_id_file(Path(term[1:]).expanduser()))
            checks.append(lambda it, ids=ids: it["item_id"] in ids)
            continue
        negate = term.startswith("!")
        key = term[1:] if negate else term
        if key not in known or not any(key in it for it in items):
            raise ValueError(
                f"unknown subset flag {key!r}; valid flags: {sorted(k for k in known if any(k in it for it in items))}"
            )
        checks.append(lambda it, key=key, negate=negate: bool(it.get(key)) != negate)
    return lambda it: all(check(it) for check in checks)


def parse_shard(spec: Union[str, ShardSpec, None]) -> Optional[ShardSpec]:
    """Parse ``"i/N"`` (0-based ``i``) into ``(i, N)``; ``None`` passes through."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, str):
        try:
            i_str, n_str = spec.split("/")
            i, n = int(i_str), int(n_str)
        except ValueError:
            raise ValueError(f"shard must look like 'i/N', got {spec!r}") from None
    else:
        i, n = int(spec[0]), int(spec[1])
    if n < 1 or not 0 <= i < n:
        raise ValueError(f"invalid shard {i}/{n}: need N >= 1 and 0 <= i < N")
    return (i, n)


def _check_known(requested: List[str], available: Iterable[str], label: str) -> set:
    """Lower-cased ``requested`` values; raise if any is not in ``available``."""
    avail = {a.lower(): a for a in available}
    unknown = [r for r in requested if r.lower() not in avail]
    if unknown:
        raise ValueError(f"unknown {label} {unknown}; available: {sorted(avail.values())}")
    return {r.lower() for r in requested}


def select_items(
    items: Sequence[Item],
    *,
    subset: Optional[str] = None,
    modality: StrList = None,
    group6: StrList = None,
    sample: Optional[int] = None,
    seed: int = 0,
    limit: Optional[int] = None,
    shard: Union[str, ShardSpec, None] = None,
) -> List[Item]:
    """Apply the selection pipeline (see module docstring) to ``items``.

    ``modality`` and ``group6`` accept a comma-separated string or a list.
    Unknown flags, modalities or groups raise ``ValueError`` (typo guard).
    """
    universe: List[Item] = sorted(items, key=lambda it: int(it["row_idx"]))
    out = universe
    if subset:
        pred = _subset_predicate(subset, universe)
        out = [it for it in out if pred(it)]
    mods = _split_list(modality)
    if mods:
        wanted = _check_known(mods, (str(it["modality"]) for it in universe), "modality")
        out = [it for it in out if str(it["modality"]).lower() in wanted]
    groups = _split_list(group6)
    if groups:
        wanted = _check_known(groups, GROUP6, "group6")
        out = [it for it in out if group6_of(it).lower() in wanted]
    if sample is not None:
        if sample < 0:
            raise ValueError("sample must be >= 0")
        if sample < len(out):
            rng = random.Random(seed)
            keep = set(rng.sample(range(len(out)), sample))
            out = [it for i, it in enumerate(out) if i in keep]
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be >= 0")
        out = out[:limit]
    sh = parse_shard(shard)
    if sh is not None:
        i, n = sh
        out = out[i::n]
    return out


def load_items(path: Union[str, Path, None] = None, **filters: Any) -> List[Item]:
    """:func:`read_items` followed by :func:`select_items` (same keyword filters)."""
    return select_items(read_items(path), **filters)


def index_items(items: Iterable[Item]) -> Dict[str, Item]:
    """``{item_id: item}``."""
    return {it["item_id"]: it for it in items}
