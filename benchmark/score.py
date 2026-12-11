"""Score a cached prediction run against the corrected U-MRG-14K benchmark.

Usage::

    python -m benchmark.score <run_dir> [--out PATH] [--items PATH] [--quiet]

``<run_dir>`` follows ``schema/predictions.md``: ``predictions.jsonl`` (one record per
``(item_id, sample_idx)``), ``masks/*.png`` and ``meta.json``. The output,
``<run_dir>/scores.parquet`` by default, has one row per record with the columns in
:data:`SCORE_COLUMNS`:

``dice``
    MedReasoner's Dice (:func:`benchmark.metrics.dice`) between the predicted mask and the GT mask.
    A missing mask (``mask_path`` null) or an empty mask scores 0.0. GT masks are never empty.
``iou_corrected`` / ``iou_released``
    MedReasoner's box IoU (:func:`benchmark.metrics.box_iou`) of the predicted box against the
    corrected ``gt_box`` and the released ``gt_box_released``. MedReasoner reports the released
    variant (``eval/eval.py`` L148-L150).

    The box scored is the one the model *emitted*: ``signals["x_pred_box_raw"]`` when the record has
    it, else ``pred_box``. The schema's ``pred_box`` must have x1 <= x2 and y1 <= y2, so the
    MedReasoner adapter stores the sorted box there and keeps the raw one in ``x_pred_box_raw``
    (``inference/medreasoner/run.py``). Upstream's ``compute_iou`` gets the raw box, and an inverted
    box (x1 > x2 or y1 > y2) always has zero intersection, so it scores IoU 0 here as upstream; on
    the sorted box it could score up to 1. If the raw box is malformed or does not sort to
    ``pred_box``, the record is inconsistent: a warning is issued and ``pred_box`` is scored.
``box_inverted``
    True when the scored box has x1 > x2 or y1 > y2 (False when there is no box). These rows have
    IoU 0 by the rule above.
``pdice_corrected`` / ``pdice_released``
    MedReasoner's pDice (:func:`benchmark.metrics.point_dice`; range [0, 2], see that docstring) of
    the first two ``pred_points`` against ``gt_points`` / ``gt_points_released``.

Missing versus malformed outputs (``box_status``, ``points_status``):

- ``"missing"``: the record has ``pred_box`` / ``pred_points`` null (the model does not emit
  boxes, or emitted none). The metric is NaN.
- ``"malformed"``: present but not 4 finite numbers / not >= 2 finite ``[x, y]`` pairs. The metric
  is 0.0, as upstream, where any parse or scoring exception sets IoU = pDice = 0
  (``eval/eval.py`` L152-L155).
- ``"ok"``: scored.

To reproduce MedReasoner's aggregate for a box/point model, treat NaN as 0 and average over all
items (failed items stay in the mean with 0: ``eval/statistic.py`` L81-L106, L160-L162);
:func:`medreasoner_mean` does this. For mask-only models (LISA, MedPLIB, BiomedParse, ...) the box
and point columns are all NaN and should not be reported.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from benchmark.gt import decode_mask_png, load_gt_mask
from benchmark.items import IMAGE_SIZE, ITEMS_PATH, items_by_id
from benchmark.metrics import box_iou, dice, point_dice

PREDICTIONS_FILE = "predictions.jsonl"
SCORES_FILE = "scores.parquet"

SCORE_COLUMNS: tuple[str, ...] = (
    "item_id",
    "sample_idx",
    "model",
    "run_id",
    "dice",
    "pred_area",
    "gt_area",
    "mask_status",
    "iou_corrected",
    "iou_released",
    "box_status",
    "box_inverted",
    "pdice_corrected",
    "pdice_released",
    "points_status",
    "error",
)
"""Column order of ``scores.parquet``. ``mask_status`` is ``"ok"``, ``"empty"`` or ``"none"``."""

GtLoader = Callable[[str], np.ndarray]

__all__ = [
    "SCORE_COLUMNS",
    "load_pred_mask",
    "medreasoner_mean",
    "read_predictions",
    "score_records",
    "score_run",
]


def read_predictions(run_dir: str | Path) -> list[dict[str, Any]]:
    """Records of ``<run_dir>/predictions.jsonl`` (blank lines skipped)."""
    path = Path(run_dir) / PREDICTIONS_FILE
    records = []
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{n}: invalid JSON ({exc})") from exc
    return records


def load_pred_mask(path: str | Path) -> np.ndarray:
    """Predicted mask PNG -> boolean ``(840, 840)`` array.

    The schema requires a single-channel 8-bit PNG of 840 x 840 with values {0, 255}. Anything
    else raises ``ValueError``; a {0, 1} mask, for instance, would otherwise score as empty.
    """
    p = Path(path)
    try:
        mask = decode_mask_png(p.read_bytes())
    except ValueError as exc:
        raise ValueError(f"{p}: {exc} (schema: single-channel PNG, values 0/255)") from exc
    if mask.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"{p}: mask shape {mask.shape} != {(IMAGE_SIZE, IMAGE_SIZE)}")
    return mask


def _finite_numbers(v: Any, n: int) -> list[float] | None:
    if not isinstance(v, (list, tuple)) or len(v) != n:
        return None
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            return None
        out.append(float(x))
    return out


def parse_box(v: Any) -> tuple[str, list[float] | None]:
    """``("missing", None)``, ``("malformed", None)`` or ``("ok", [x1, y1, x2, y2])``."""
    if v is None:
        return "missing", None
    box = _finite_numbers(v, 4)
    return ("ok", box) if box is not None else ("malformed", None)


def parse_points(v: Any) -> tuple[str, list[list[float]] | None]:
    """``("missing", None)``, ``("malformed", None)`` or ``("ok", [[x, y], [x, y]])`` (first two)."""
    if v is None:
        return "missing", None
    if not isinstance(v, (list, tuple)) or len(v) < 2:
        return "malformed", None
    pts = [_finite_numbers(p, 2) for p in v[:2]]
    if any(p is None for p in pts):
        return "malformed", None
    return "ok", pts  # type: ignore[return-value]


RAW_BOX_SIGNAL = "x_pred_box_raw"
"""Signal key holding the box exactly as emitted, when ``pred_box`` had to be sorted for the schema."""


def _emitted_box(rec: Mapping[str, Any], box: list[float]) -> list[float]:
    """The box the model emitted: ``signals[RAW_BOX_SIGNAL]`` if present and consistent, else ``box``.

    ``box`` is the parsed ``pred_box``. The raw box is used only if it is 4 finite numbers whose
    sorted form (``[min x, min y, max x, max y]``) equals ``box``; otherwise a warning is issued and
    ``box`` is returned unchanged.
    """
    signals = rec.get("signals")
    raw = signals.get(RAW_BOX_SIGNAL) if isinstance(signals, Mapping) else None
    if raw is None:
        return box
    status, raw_box = parse_box(raw)
    if raw_box is not None:
        x1, y1, x2, y2 = raw_box
        if [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)] == box:
            return raw_box
    warnings.warn(f"{rec.get('item_id')} sample {rec.get('sample_idx')}: signals.{RAW_BOX_SIGNAL}={raw!r} "
                  f"({status}) does not sort to pred_box={box}; scoring pred_box", stacklevel=3)
    return box


def _score_one(rec: Mapping[str, Any], item: Mapping[str, Any], run_dir: Path,
               gt_loader: GtLoader) -> dict[str, Any]:
    gt = gt_loader(item["item_id"])
    mask_path = rec.get("mask_path")
    if mask_path is None:
        pred_area, d, mask_status = 0, 0.0, "none"
    else:
        pred = load_pred_mask(run_dir / mask_path)
        pred_area = int(pred.sum())
        d = dice(pred, gt)  # 0.0 when the prediction is empty
        mask_status = "ok" if pred_area else "empty"
        if "mask_empty" in rec and rec["mask_empty"] is not None and bool(rec["mask_empty"]) != (pred_area == 0):
            warnings.warn(f"{rec['item_id']} sample {rec['sample_idx']}: mask_empty={rec['mask_empty']} "
                          f"but the PNG has {pred_area} foreground pixels", stacklevel=2)

    box_status, box = parse_box(rec.get("pred_box"))
    if box is not None:
        box = _emitted_box(rec, box)
        iou_c, iou_r = box_iou(box, item["gt_box"]), box_iou(box, item["gt_box_released"])
    else:
        iou_c = iou_r = (math.nan if box_status == "missing" else 0.0)

    pts_status, pts = parse_points(rec.get("pred_points"))
    if pts is not None:
        pd_c, pd_r = point_dice(pts, item["gt_points"]), point_dice(pts, item["gt_points_released"])
    else:
        pd_c = pd_r = (math.nan if pts_status == "missing" else 0.0)

    return {
        "item_id": item["item_id"],
        "sample_idx": int(rec["sample_idx"]),
        "model": rec.get("model"),
        "run_id": rec.get("run_id"),
        "dice": float(d),
        "pred_area": pred_area,
        "gt_area": int(gt.sum()),
        "mask_status": mask_status,
        "iou_corrected": float(iou_c),
        "iou_released": float(iou_r),
        "box_status": box_status,
        "box_inverted": bool(box is not None and (box[0] > box[2] or box[1] > box[3])),
        "pdice_corrected": float(pd_c),
        "pdice_released": float(pd_r),
        "points_status": pts_status,
        "error": rec.get("error"),
    }


def score_records(records: Iterable[Mapping[str, Any]], run_dir: str | Path,
                  items: Mapping[str, Mapping[str, Any]],
                  gt_loader: GtLoader = load_gt_mask) -> pd.DataFrame:
    """Score prediction records (see module docstring) and return a frame in item order.

    ``items`` maps ``item_id`` to an item of ``items.jsonl`` (needs ``gt_box``,
    ``gt_box_released``, ``gt_points``, ``gt_points_released`` and, for ordering, ``row_idx``).
    Raises ``ValueError`` on unknown item ids, duplicate ``(item_id, sample_idx)`` pairs or
    malformed masks, and ``FileNotFoundError`` if a referenced mask file is missing.
    """
    run_dir = Path(run_dir)
    recs = list(records)
    seen: set[tuple[str, int]] = set()
    for rec in recs:
        if "item_id" not in rec or "sample_idx" not in rec:
            raise ValueError(f"record without item_id/sample_idx: {dict(rec)!r:.200}")
        if rec["item_id"] not in items:
            raise ValueError(f"unknown item_id {rec['item_id']!r}")
        key = (rec["item_id"], int(rec["sample_idx"]))
        if key in seen:
            raise ValueError(f"duplicate record for {key}")
        seen.add(key)
    order = sorted(recs, key=lambda r: (items[r["item_id"]].get("row_idx", 0), int(r["sample_idx"])))
    rows = [_score_one(r, items[r["item_id"]], run_dir, gt_loader) for r in order]
    df = pd.DataFrame(rows, columns=list(SCORE_COLUMNS))
    return df.astype({"sample_idx": "int64", "pred_area": "int64", "gt_area": "int64"})


def score_run(run_dir: str | Path, *, items_path: str | Path | None = None,
              gt_loader: GtLoader = load_gt_mask, out_path: str | Path | None = None,
              write: bool = True) -> pd.DataFrame:
    """Score ``run_dir`` and (by default) write ``<run_dir>/scores.parquet``."""
    run_dir = Path(run_dir)
    items = items_by_id(items_path if items_path is not None else ITEMS_PATH)
    df = score_records(read_predictions(run_dir), run_dir, items, gt_loader)
    if write:
        df.to_parquet(Path(out_path) if out_path is not None else run_dir / SCORES_FILE, index=False)
    return df


def medreasoner_mean(values: pd.Series) -> float:
    """Mean with NaN counted as 0, as MedReasoner averages failed items (``eval/statistic.py`` L81-L124)."""
    return float(values.fillna(0.0).mean()) if len(values) else math.nan


def summarize(df: pd.DataFrame, items: Mapping[str, Mapping[str, Any]]) -> str:
    """Short text summary on ``sample_idx == 0`` (full test, mis-scaled items, shared clean subset)."""
    s0 = df[df["sample_idx"] == 0]
    lines = [f"records {len(df)}  items {df['item_id'].nunique()}/{len(items)}  "
             f"greedy (sample 0) records {len(s0)}  samples per item max {df.groupby('item_id').size().max() if len(df) else 0}"]
    emits_box = bool((s0["box_status"] != "missing").any())
    emits_pts = bool((s0["points_status"] != "missing").any())
    subsets = {
        "all": np.ones(len(s0), bool),
        "mis_scaled": s0["item_id"].map(lambda i: items[i]["mis_scaled"]).to_numpy(bool),
        "clean_shared_strict": s0["item_id"].map(lambda i: items[i]["clean_shared_strict"]).to_numpy(bool),
    }
    for name, m in subsets.items():
        part = s0[m]
        parts = [f"{name:<20} n={len(part):5d}  Dice {part['dice'].mean():.4f}"]
        if emits_box:
            parts.append(f"IoU corrected {medreasoner_mean(part['iou_corrected']):.4f} "
                         f"released {medreasoner_mean(part['iou_released']):.4f}")
        if emits_pts:
            parts.append(f"pDice corrected {medreasoner_mean(part['pdice_corrected']):.4f} "
                         f"released {medreasoner_mean(part['pdice_released']):.4f}")
        lines.append("  ".join(parts))
    if emits_box or emits_pts:
        lines.append("(IoU/pDice: missing outputs counted as 0, as MedReasoner does)")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score a prediction run (schema/predictions.md) on corrected U-MRG-14K.")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help=f"output parquet (default <run_dir>/{SCORES_FILE})")
    ap.add_argument("--items", type=Path, default=None, help="items.jsonl (default: the packaged one)")
    ap.add_argument("--quiet", action="store_true", help="do not print the summary")
    args = ap.parse_args(argv)
    df = score_run(args.run_dir, items_path=args.items, out_path=args.out)
    out = args.out or args.run_dir / SCORES_FILE
    if not args.quiet:
        print(summarize(df, items_by_id(args.items if args.items is not None else ITEMS_PATH)))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
