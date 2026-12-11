"""Reader and validator for the cached-prediction format.

The format is specified in ``schema/predictions.md``::

    runs/<model>/<run_id>/
      meta.json
      predictions.jsonl        # one record per (item_id, sample_idx)
      masks/<item_id_safe>__<sample_idx>.png

Run directories are produced by model adapters on another machine, so
everything read here is treated as untrusted data: JSON is parsed strictly
(NaN/Infinity rejected), mask paths must stay inside the run directory, and
PNG headers are checked before pixel data is decoded.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image

__all__ = [
    "MASK_SIZE",
    "RECORD_FIELDS",
    "META_KEYS",
    "KNOWN_SIGNALS",
    "IMAGE_VARIANTS",
    "safe_item_id",
    "safe_item_ids",
    "mask_filename",
    "Run",
    "load_meta",
    "read_records",
    "load_run",
    "signals_frame",
    "resolve_mask_path",
    "load_mask",
    "validate_run",
]

MASK_SIZE = (840, 840)  # (width, height)
IMAGE_VARIANTS = ("released-grey", "colour-restored")

RECORD_FIELDS: tuple[str, ...] = (
    "item_id",
    "model",
    "run_id",
    "sample_idx",
    "mask_path",
    "mask_empty",
    "pred_box",
    "pred_points",
    "seg_emitted",
    "text",
    "signals",
    "latency_s",
    "error",
)

META_KEYS: tuple[str, ...] = (
    "model",
    "run_id",
    "weights",
    "code_commit",
    "env",
    "decoding",
    "logprob_top_k",
    "gpu",
    "started_at",
    "finished_at",
    "n_items",
    "image_variant",
    "notes",
)

#: Signal keys defined by the schema and the JSON type of their value.
KNOWN_SIGNALS: dict[str, str] = {
    "seq_logprob": "number",
    "mean_token_entropy": "number",
    "coord_token_entropy": "number",
    "seg_token_prob": "number",
    "seg_pred_iou": "number",
    "seg_multimask_ious": "number_list",
    "seg_prompt_agreement": "number",
    "router_entropy": "number",
    "router_logits_path": "path",
    "presence_pvalue": "number",
    "box_out_of_image": "bool",
}

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]")


# ------------------------------------------------------------------ file names


def safe_item_id(item_id: str) -> str:
    """``item_id`` with every character outside ``[A-Za-z0-9._-]`` replaced by ``_``."""
    return _SAFE_RE.sub("_", item_id)


def _sha8(item_id: str) -> str:
    return hashlib.sha1(item_id.encode("utf-8")).hexdigest()[:8]


def safe_item_ids(item_ids: Iterable[str]) -> dict[str, str]:
    """Safe ids for a set of item ids, with the schema's collision rule: ids that
    collide after sanitising get ``__<sha1(item_id)[:8]>`` appended."""
    ids = list(dict.fromkeys(item_ids))
    plain = {i: safe_item_id(i) for i in ids}
    counts = Counter(plain.values())
    return {i: (p if counts[p] == 1 else f"{p}__{_sha8(i)}") for i, p in plain.items()}


def mask_filename(item_id: str, sample_idx: int, safe_id: str | None = None) -> str:
    """``<item_id_safe>__<sample_idx>.png``."""
    return f"{safe_id if safe_id is not None else safe_item_id(item_id)}__{int(sample_idx)}.png"


# --------------------------------------------------------------------- loading


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name}")


def _loads(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_constant)


def load_meta(run_dir: str | Path) -> dict[str, Any]:
    """Parse ``meta.json``."""
    meta = _loads(Path(run_dir, "meta.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("meta.json must hold a JSON object")
    return meta


def read_records(run_dir: str | Path) -> list[dict[str, Any]]:
    """Parse ``predictions.jsonl`` (blank lines skipped). Raises on malformed JSON;
    use :func:`validate_run` for a full report."""
    out = []
    with Path(run_dir, "predictions.jsonl").open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            rec = _loads(line)
            if not isinstance(rec, dict):
                raise ValueError(f"predictions.jsonl:{line_no}: record is not an object")
            out.append(rec)
    return out


@dataclass(eq=False)
class Run:
    """A loaded run: directory, ``meta.json`` and the records as a DataFrame.

    ``records`` has the schema fields as columns (``signals`` kept as a dict
    column) plus one ``sig.<key>`` column per scalar signal key.
    """

    run_dir: Path
    meta: dict[str, Any]
    records: pd.DataFrame

    @property
    def run_id(self) -> str:
        return str(self.meta.get("run_id", self.run_dir.name))

    @property
    def model(self) -> str:
        return str(self.meta.get("model", self.run_dir.parent.name))


def load_run(run_dir: str | Path, *, validate: bool = False, check_masks: bool = False) -> Run:
    """Load a run directory. With ``validate=True`` raise ``ValueError`` listing
    the problems found by :func:`validate_run`."""
    run_dir = Path(run_dir)
    if validate:
        errors = validate_run(run_dir, check_masks=check_masks)
        if errors:
            raise ValueError(f"invalid run {run_dir}:\n  " + "\n  ".join(errors))
    meta = load_meta(run_dir)
    recs = read_records(run_dir)
    df = pd.DataFrame(recs, columns=list(RECORD_FIELDS)) if recs else pd.DataFrame(columns=list(RECORD_FIELDS))
    sig_keys: dict[str, None] = {}
    for sig in df["signals"]:
        if isinstance(sig, dict):
            for k, v in sig.items():
                if v is None or isinstance(v, (int, float, bool)):
                    sig_keys.setdefault(k, None)
    for k in sig_keys:
        df[f"sig.{k}"] = [
            _scalar(sig.get(k)) if isinstance(sig, dict) else np.nan for sig in df["signals"]
        ]
    if len(df):
        df["sample_idx"] = df["sample_idx"].astype(int)
    return Run(run_dir, meta, df)


def _scalar(v: Any) -> float:
    if v is None or isinstance(v, (list, dict, str)):
        return float("nan")
    return float(v)


def signals_frame(run: Run | pd.DataFrame, sample_idx: int = 0) -> pd.DataFrame:
    """One row per item for one sample (default the greedy output): every scalar
    signal (``sig.<key>`` renamed to ``<key>``) plus ``mask_empty`` and
    ``seg_emitted`` as floats (NaN when null), indexed by ``item_id``."""
    df = run.records if isinstance(run, Run) else run
    sub = df[df["sample_idx"] == sample_idx]
    if sub["item_id"].duplicated().any():
        raise ValueError("duplicate (item_id, sample_idx) records")
    cols = {c: c[4:] for c in sub.columns if c.startswith("sig.")}
    out = sub.set_index("item_id")[list(cols)].rename(columns=cols).astype(float)
    out["mask_empty"] = sub.set_index("item_id")["mask_empty"].map(
        lambda v: float(v) if isinstance(v, bool) else np.nan
    )
    out["seg_emitted"] = sub.set_index("item_id")["seg_emitted"].map(
        lambda v: float(v) if isinstance(v, bool) else np.nan
    )
    return out


def resolve_mask_path(run_dir: str | Path, mask_path: str) -> Path:
    """Resolve a record's ``mask_path`` safely: it must be relative, use no
    ``..``, and stay inside ``run_dir`` after resolving symlinks."""
    pp = PurePosixPath(mask_path)
    if pp.is_absolute() or "\\" in mask_path or any(part == ".." for part in pp.parts) or not pp.parts:
        raise ValueError(f"unsafe mask_path {mask_path!r}")
    root = Path(run_dir).resolve()
    full = (root / Path(*pp.parts)).resolve()
    if not full.is_relative_to(root):
        raise ValueError(f"mask_path {mask_path!r} escapes the run directory")
    return full


def load_mask(run_dir: str | Path, mask_path: str | None) -> NDArray[np.bool_] | None:
    """Boolean mask (H, W) from a record's ``mask_path``; ``None`` if the path is null."""
    if mask_path is None:
        return None
    full = resolve_mask_path(run_dir, mask_path)
    with Image.open(full) as im:
        if im.size != MASK_SIZE:
            raise ValueError(f"{mask_path}: size {im.size}, expected {MASK_SIZE}")
        if im.mode != "L":
            raise ValueError(f"{mask_path}: mode {im.mode}, expected 8-bit single channel 'L'")
        arr = np.asarray(im)
    return arr > 127


# ------------------------------------------------------------------ validation


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _item_ids_from(items: Any) -> set[str]:
    if items is None:
        return set()
    if isinstance(items, pd.DataFrame):
        for col in ("item_id", "id"):
            if col in items:
                return set(map(str, items[col]))
        raise ValueError("items frame needs an 'item_id' or 'id' column")
    if isinstance(items, (str, Path)):
        from .analysis import load_table  # local import to avoid a cycle

        return _item_ids_from(load_table(items))
    return set(map(str, items))


def _check_record(rec: dict[str, Any], where: str, meta: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    missing = [f for f in RECORD_FIELDS if f not in rec]
    if missing:
        errs.append(f"{where}: missing fields {missing}")
    extra = [f for f in rec if f not in RECORD_FIELDS]
    if extra:
        errs.append(f"{where}: unknown fields {extra} (new signals go in 'signals' with an x_ prefix)")
    if "item_id" in rec and (not isinstance(rec["item_id"], str) or not rec["item_id"]):
        errs.append(f"{where}: item_id must be a non-empty string")
    if "model" in rec and rec["model"] != meta.get("model"):
        errs.append(f"{where}: model {rec['model']!r} differs from meta.json {meta.get('model')!r}")
    if "run_id" in rec and rec["run_id"] != meta.get("run_id"):
        errs.append(f"{where}: run_id {rec['run_id']!r} differs from meta.json {meta.get('run_id')!r}")
    if "sample_idx" in rec and not (_is_int(rec["sample_idx"]) and rec["sample_idx"] >= 0):
        errs.append(f"{where}: sample_idx must be an int >= 0")
    mp = rec.get("mask_path")
    if "mask_path" in rec and mp is not None and not isinstance(mp, str):
        errs.append(f"{where}: mask_path must be a string or null")
    if "mask_empty" in rec and not isinstance(rec["mask_empty"], bool):
        errs.append(f"{where}: mask_empty must be a bool")
    if mp is None and rec.get("mask_empty") is False:
        errs.append(f"{where}: mask_path is null but mask_empty is false")
    box = rec.get("pred_box")
    if box is not None:
        if not (isinstance(box, list) and len(box) == 4 and all(_is_num(v) for v in box)):
            errs.append(f"{where}: pred_box must be null or [x1, y1, x2, y2] of finite numbers")
        elif box[0] > box[2] or box[1] > box[3]:
            errs.append(f"{where}: pred_box has x1 > x2 or y1 > y2")
    pts = rec.get("pred_points")
    if pts is not None and not (
        isinstance(pts, list)
        and all(isinstance(p, list) and len(p) == 2 and all(_is_num(v) for v in p) for p in pts)
    ):
        errs.append(f"{where}: pred_points must be null or a list of [x, y] pairs")
    if "seg_emitted" in rec and rec["seg_emitted"] is not None and not isinstance(rec["seg_emitted"], bool):
        errs.append(f"{where}: seg_emitted must be a bool or null")
    if "text" in rec and not isinstance(rec["text"], str):
        errs.append(f"{where}: text must be a string")
    if "latency_s" in rec and not (_is_num(rec["latency_s"]) and rec["latency_s"] >= 0):
        errs.append(f"{where}: latency_s must be a finite number >= 0")
    if "error" in rec and rec["error"] is not None and not isinstance(rec["error"], str):
        errs.append(f"{where}: error must be a string or null")
    sig = rec.get("signals")
    if "signals" in rec:
        if not isinstance(sig, dict):
            errs.append(f"{where}: signals must be an object")
        else:
            for k, v in sig.items():
                kind = KNOWN_SIGNALS.get(k)
                if kind is None and not k.startswith("x_"):
                    errs.append(f"{where}: unknown signal {k!r} (custom signals need an x_ prefix)")
                    continue
                if v is None:
                    continue
                if kind == "number" and not _is_num(v):
                    errs.append(f"{where}: signal {k} must be a finite number or null")
                elif kind == "bool" and not isinstance(v, bool):
                    errs.append(f"{where}: signal {k} must be a bool or null")
                elif kind == "number_list" and not (isinstance(v, list) and all(_is_num(x) for x in v)):
                    errs.append(f"{where}: signal {k} must be a list of finite numbers or null")
                elif kind == "path" and not isinstance(v, str):
                    errs.append(f"{where}: signal {k} must be a relative path string or null")
                elif kind is None and not (_is_num(v) or isinstance(v, (bool, str, list))):
                    errs.append(f"{where}: custom signal {k} has an unsupported value")
    return errs


def _check_mask_file(run_dir: Path, rec: dict[str, Any], where: str) -> list[str]:
    mp = rec["mask_path"]
    try:
        full = resolve_mask_path(run_dir, mp)
    except ValueError as exc:
        return [f"{where}: {exc}"]
    if not full.is_file():
        return [f"{where}: mask file {mp} not found"]
    try:
        with Image.open(full) as im:
            if im.format != "PNG":
                return [f"{where}: {mp} is {im.format}, expected PNG"]
            if im.size != MASK_SIZE:
                return [f"{where}: {mp} has size {im.size}, expected {MASK_SIZE}"]
            if im.mode != "L":
                return [f"{where}: {mp} has mode {im.mode}, expected 'L' (8-bit, one channel)"]
            arr = np.asarray(im)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        return [f"{where}: cannot read {mp}: {exc}"]
    errs = []
    vals = np.unique(arr)
    if not np.isin(vals, (0, 255)).all():
        errs.append(f"{where}: {mp} has values other than 0/255 ({vals[:6].tolist()}...)")
    empty = not bool((arr > 127).any())
    if isinstance(rec.get("mask_empty"), bool) and rec["mask_empty"] != empty:
        errs.append(f"{where}: mask_empty={rec['mask_empty']} but {mp} is {'empty' if empty else 'non-empty'}")
    return errs


def validate_run(
    run_dir: str | Path,
    items: Any = None,
    *,
    check_masks: bool = True,
    max_errors: int = 200,
) -> list[str]:
    """Check a run directory against ``schema/predictions.md``.

    Returns a list of human-readable problems (empty if the run is valid).

    Checks: ``meta.json`` keys and values (``run_id`` equals the directory
    name, ``image_variant``, ``n_items``); every record's fields and types;
    signal keys (schema names or ``x_`` prefix) and value types; unique
    ``(item_id, sample_idx)``; a greedy record (``sample_idx = 0``) per item;
    complete samples ``0..K`` when ``meta.decoding.K`` is set; mask paths
    (relative, inside the run, named ``masks/<item_id_safe>__<sample_idx>.png``);
    and, with ``check_masks``, that each PNG is 840x840 8-bit single channel
    with values in {0, 255} and agrees with ``mask_empty``. If ``items`` (a
    frame, a path or an iterable of ids) is given, unknown item ids and items
    with no record are reported too.
    """
    run_dir = Path(run_dir)
    errors: list[str] = []

    def add(msgs: Iterable[str]) -> None:
        errors.extend(msgs)

    if not run_dir.is_dir():
        return [f"{run_dir}: not a directory"]
    meta: dict[str, Any] = {}
    try:
        meta = load_meta(run_dir)
    except FileNotFoundError:
        add(["meta.json: missing"])
    except (ValueError, UnicodeDecodeError) as exc:
        add([f"meta.json: cannot parse ({exc})"])
    if meta:
        miss = [k for k in META_KEYS if k not in meta]
        if miss:
            add([f"meta.json: missing keys {miss}"])
        if "run_id" in meta and meta["run_id"] != run_dir.name:
            add([f"meta.json: run_id {meta['run_id']!r} differs from directory name {run_dir.name!r}"])
        if "image_variant" in meta and meta["image_variant"] not in IMAGE_VARIANTS:
            add([f"meta.json: image_variant must be one of {IMAGE_VARIANTS}"])
        if "n_items" in meta and not (_is_int(meta["n_items"]) and meta["n_items"] >= 0):
            add(["meta.json: n_items must be an int >= 0"])
        if "decoding" in meta and not isinstance(meta["decoding"], dict):
            add(["meta.json: decoding must be an object"])

    records: list[tuple[int, dict[str, Any]]] = []
    pred_file = run_dir / "predictions.jsonl"
    if not pred_file.is_file():
        add(["predictions.jsonl: missing"])
    else:
        with pred_file.open(encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    rec = _loads(line)
                except ValueError as exc:
                    add([f"predictions.jsonl:{line_no}: invalid JSON ({exc})"])
                    continue
                if not isinstance(rec, dict):
                    add([f"predictions.jsonl:{line_no}: record is not an object"])
                    continue
                records.append((line_no, rec))

    for line_no, rec in records:
        add(_check_record(rec, f"predictions.jsonl:{line_no}", meta))
        if len(errors) >= max_errors:
            break

    # Cross-record checks.
    ids = [r["item_id"] for _, r in records if isinstance(r.get("item_id"), str)]
    known = _item_ids_from(items)
    safe = safe_item_ids(sorted(set(ids) | known))
    seen: dict[tuple[str, int], int] = {}
    samples: dict[str, set[int]] = defaultdict(set)
    for line_no, rec in records:
        iid, idx = rec.get("item_id"), rec.get("sample_idx")
        if not (isinstance(iid, str) and _is_int(idx)):
            continue
        key = (iid, idx)
        if key in seen:
            add([f"predictions.jsonl:{line_no}: duplicate (item_id, sample_idx) also on line {seen[key]}"])
        else:
            seen[key] = line_no
        samples[iid].add(idx)
        mp = rec.get("mask_path")
        if isinstance(mp, str):
            expected = {
                f"masks/{mask_filename(iid, idx, safe[iid])}",
                f"masks/{mask_filename(iid, idx, safe_item_id(iid) + '__' + _sha8(iid))}",
            }
            if mp not in expected:
                add([f"predictions.jsonl:{line_no}: mask_path {mp!r} should be {sorted(expected)[0]!r}"])
            if check_masks:
                add(_check_mask_file(run_dir, rec, f"predictions.jsonl:{line_no}"))
        if len(errors) >= max_errors:
            break

    no_greedy = [i for i, s in samples.items() if 0 not in s]
    if no_greedy:
        add([f"{len(no_greedy)} item(s) have no sample_idx 0 record, e.g. {no_greedy[:3]}"])
    k = meta.get("decoding", {}).get("K") if isinstance(meta.get("decoding"), dict) else None
    if _is_int(k):
        want = set(range(int(k) + 1))
        incomplete = [i for i, s in samples.items() if s != want]
        if incomplete:
            add([f"{len(incomplete)} item(s) do not have exactly samples 0..{k}, e.g. {incomplete[:3]}"])
    if meta and _is_int(meta.get("n_items")) and samples and meta["n_items"] != len(samples):
        add([f"meta.json: n_items={meta['n_items']} but predictions cover {len(samples)} items"])
    if known:
        unknown = sorted(set(samples) - known)
        if unknown:
            add([f"{len(unknown)} item_id(s) not in the benchmark items, e.g. {unknown[:3]}"])
        absent = sorted(known - set(samples))
        if absent:
            add([f"{len(absent)} benchmark item(s) have no predictions, e.g. {absent[:3]}"])
    if len(errors) > max_errors:
        errors = errors[:max_errors] + [f"... truncated after {max_errors} errors"]
    return errors
