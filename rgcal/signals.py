"""Abstention signals: orientation to a confidence score and multi-sample signals.

Every calibration routine expects a *confidence* (higher = more confident).
:func:`to_confidence` converts a raw signal using :data:`SIGNAL_ORIENTATION`
(``+1``: higher is more confident; ``-1``: higher is less confident, e.g.
entropy). Missing values become ``-inf`` (always abstain) by default.

Multi-sample signals are computed offline from the K sampled chains
(``sample_idx = 1..K``), as the schema prescribes:

* ``ms_greedy_mean_dice``: mean over the K samples of Dice(greedy mask,
  sample mask), and 0 when the greedy mask is empty. This is the analysis
  plan's primary signal S_agree (Sec. 11.1). A failed chain counts as an
  empty mask and so contributes Dice 0;
* ``ms_pairwise_dice``: mean pairwise Dice among the K sampled masks (the
  ensemble-agreement score that Zenk et al., MedIA 2025, found best for
  conventional segmenters);
* ``ms_greedy_majority_dice``: Dice between the greedy mask (sample 0) and the
  pixel-wise strict-majority mask of the K samples;
* ``ms_empty_frac``: fraction of the K chains that produced no foreground
  (missing mask, inference error or an empty mask);
* ``ms_box_pairwise_iou``: mean pairwise IoU of the K sampled boxes (the
  pre-segmenter spatial-dispersion baseline in the spirit of SafeGround);
* ``ms_point_dispersion``: mean distance (pixels) of the K samples' mean
  points to their centroid.

Dice convention: ``Dice(empty, empty) = 1`` (two empty masks agree).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .predictions import Run, load_mask, load_run

__all__ = [
    "SIGNAL_ORIENTATION",
    "MULTISAMPLE_SIGNALS",
    "orientation",
    "to_confidence",
    "dice",
    "pairwise_dice_matrix",
    "mean_pairwise_dice",
    "majority_mask",
    "box_iou",
    "multisample_signals",
    "compute_multisample_signals",
]

#: +1: higher value = more confident; -1: higher value = less confident.
SIGNAL_ORIENTATION: dict[str, int] = {
    "seq_logprob": +1,
    "mean_token_entropy": -1,
    "coord_token_entropy": -1,
    "seg_token_prob": +1,
    "seg_pred_iou": +1,
    "seg_prompt_agreement": +1,
    "router_entropy": -1,
    # BiomedParse: a small presence p-value flags an absent/invalid target.
    "presence_pvalue": +1,
    "box_out_of_image": -1,
    "mask_empty": -1,
    "seg_emitted": +1,
    "ms_greedy_mean_dice": +1,
    "ms_pairwise_dice": +1,
    "ms_greedy_majority_dice": +1,
    "ms_empty_frac": -1,
    "ms_box_pairwise_iou": +1,
    "ms_point_dispersion": -1,
}

MULTISAMPLE_SIGNALS: tuple[str, ...] = (
    "ms_greedy_mean_dice",
    "ms_pairwise_dice",
    "ms_greedy_majority_dice",
    "ms_empty_frac",
    "ms_box_pairwise_iou",
    "ms_point_dispersion",
)


def orientation(signal: str, overrides: Mapping[str, int] | None = None) -> int:
    """Orientation (+1/-1) of a signal; ``overrides`` wins over the defaults.

    Custom ``x_`` signals have no default and must be given in ``overrides``.
    """
    table = {**SIGNAL_ORIENTATION, **(overrides or {})}
    if signal not in table:
        raise KeyError(
            f"no orientation for signal {signal!r}; pass overrides={{{signal!r}: +1 or -1}}"
        )
    o = int(table[signal])
    if o not in (1, -1):
        raise ValueError(f"orientation must be +1 or -1, got {o}")
    return o


def to_confidence(
    values: ArrayLike,
    signal: str | None = None,
    *,
    orient: int | None = None,
    overrides: Mapping[str, int] | None = None,
    nan_policy: Literal["lowest", "raise"] = "lowest",
) -> NDArray[np.float64]:
    """Convert raw signal values to a confidence score (higher = more confident).

    Give either the signal name (looked up in :data:`SIGNAL_ORIENTATION` /
    ``overrides``) or ``orient`` directly. NaN (missing signal) becomes
    ``-inf`` so that the item is answered only by a rule that answers
    everything; ``nan_policy="raise"`` raises instead.
    """
    if orient is None:
        if signal is None:
            raise ValueError("give a signal name or orient")
        orient = orientation(signal, overrides)
    if orient not in (1, -1):
        raise ValueError("orient must be +1 or -1")
    v = np.asarray(values, dtype=np.float64).reshape(-1) * float(orient)
    nan = np.isnan(v)
    if nan.any():
        if nan_policy == "raise":
            raise ValueError(f"{int(nan.sum())} missing values in signal {signal!r}")
        v = np.where(nan, -np.inf, v)
    return v


# --------------------------------------------------------------- mask agreement


def dice(a: ArrayLike, b: ArrayLike) -> float:
    """Dice coefficient of two boolean masks; 1.0 when both are empty."""
    x = np.asarray(a, dtype=bool)
    y = np.asarray(b, dtype=bool)
    if x.shape != y.shape:
        raise ValueError(f"mask shapes differ: {x.shape} vs {y.shape}")
    sx, sy = int(x.sum()), int(y.sum())
    if sx + sy == 0:
        return 1.0
    return 2.0 * int(np.logical_and(x, y).sum()) / (sx + sy)


def _stack(masks: Sequence[ArrayLike]) -> NDArray[np.float32]:
    arrs = [np.asarray(m, dtype=bool).reshape(-1) for m in masks]
    if not arrs:
        return np.zeros((0, 0), dtype=np.float32)
    if len({a.size for a in arrs}) != 1:
        raise ValueError("all masks must have the same shape")
    return np.stack(arrs).astype(np.float32)


def pairwise_dice_matrix(masks: Sequence[ArrayLike]) -> NDArray[np.float64]:
    """K x K matrix of Dice between masks (diagonal 1). Uses one matrix product;
    counts below 2**24 are exact in float32."""
    m = _stack(masks)
    if m.shape[0] == 0:
        return np.zeros((0, 0))
    inter = (m @ m.T).astype(np.float64)
    size = np.diag(inter).copy()
    denom = size[:, None] + size[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(denom > 0, 2.0 * inter / denom, 1.0)
    return d


def mean_pairwise_dice(masks: Sequence[ArrayLike]) -> float:
    """Mean Dice over the ``K (K - 1) / 2`` pairs; NaN when ``K < 2``."""
    k = len(masks)
    if k < 2:
        return float("nan")
    d = pairwise_dice_matrix(masks)
    iu = np.triu_indices(k, 1)
    return float(d[iu].mean())


def majority_mask(masks: Sequence[ArrayLike]) -> NDArray[np.bool_]:
    """Pixel-wise strict majority (> K/2 of the masks); ties with even K are off."""
    if not masks:
        raise ValueError("need at least one mask")
    stack = np.stack([np.asarray(m, dtype=bool) for m in masks])
    return stack.sum(axis=0) * 2 > len(masks)


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two ``[x1, y1, x2, y2]`` boxes; 1.0 for two zero-area identical boxes."""
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    if union <= 0:
        return 1.0 if list(a) == list(b) else 0.0
    return inter / union


def multisample_signals(
    greedy: ArrayLike | None,
    samples: Sequence[ArrayLike | None],
    *,
    boxes: Sequence[Sequence[float] | None] | None = None,
    points: Sequence[Sequence[Sequence[float]] | None] | None = None,
    shape: tuple[int, int] = (840, 840),
) -> dict[str, float]:
    """Multi-sample signals for one item.

    ``greedy`` is the sample-0 mask and ``samples`` the masks of samples 1..K
    (``None`` = no mask, treated as empty). ``boxes``/``points`` are the K
    samples' ``pred_box``/``pred_points`` (``None`` entries are skipped).
    """
    k = len(samples)
    filled = [np.zeros(shape, dtype=bool) if m is None else np.asarray(m, dtype=bool) for m in samples]
    out: dict[str, float] = {"ms_k": float(k)}
    out["ms_empty_frac"] = float(np.mean([not m.any() for m in filled])) if k else float("nan")
    out["ms_pairwise_dice"] = mean_pairwise_dice(filled)
    if k:
        g = np.zeros(shape, dtype=bool) if greedy is None else np.asarray(greedy, dtype=bool)
        out["ms_greedy_mean_dice"] = float(np.mean([dice(g, m) for m in filled])) if g.any() else 0.0
        out["ms_greedy_majority_dice"] = dice(g, majority_mask(filled))
    else:
        out["ms_greedy_mean_dice"] = float("nan")
        out["ms_greedy_majority_dice"] = float("nan")
    bxs = [b for b in (boxes or []) if b is not None]
    if len(bxs) >= 2:
        out["ms_box_pairwise_iou"] = float(np.mean([box_iou(a, b) for a, b in combinations(bxs, 2)]))
    else:
        out["ms_box_pairwise_iou"] = float("nan")
    centres = [np.mean(np.asarray(p, dtype=float), axis=0) for p in (points or []) if p]
    if len(centres) >= 2:
        c = np.stack(centres)
        out["ms_point_dispersion"] = float(np.linalg.norm(c - c.mean(axis=0), axis=1).mean())
    else:
        out["ms_point_dispersion"] = float("nan")
    return out


def compute_multisample_signals(
    run: Run | str | Path,
    item_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Multi-sample signals for every item of a run, from its mask PNGs.

    Returns a frame indexed by ``item_id`` with columns ``ms_k`` and the
    :data:`MULTISAMPLE_SIGNALS`. Items with no sampled chains get NaN.
    Records with an inference ``error`` or a null ``mask_path`` count as empty
    masks.
    """
    run = run if isinstance(run, Run) else load_run(run)
    recs = run.records
    if item_ids is not None:
        recs = recs[recs["item_id"].isin(set(item_ids))]
    rows: dict[str, dict[str, float]] = {}
    for iid, grp in recs.groupby("item_id", sort=False):
        grp = grp.sort_values("sample_idx")
        g0 = grp[grp["sample_idx"] == 0]
        sampled = grp[grp["sample_idx"] > 0]

        def mask_of(rec: Any) -> NDArray[np.bool_] | None:
            path = rec.get("mask_path")
            if isinstance(rec.get("error"), str) or not isinstance(path, str):
                return None
            return load_mask(run.run_dir, path)

        greedy = mask_of(g0.iloc[0]) if len(g0) else None
        samples = [mask_of(r) for _, r in sampled.iterrows()]
        boxes = [r["pred_box"] if isinstance(r["pred_box"], list) else None for _, r in sampled.iterrows()]
        points = [r["pred_points"] if isinstance(r["pred_points"], list) else None for _, r in sampled.iterrows()]
        rows[str(iid)] = multisample_signals(greedy, samples, boxes=boxes, points=points)
    cols = ["ms_k", *MULTISAMPLE_SIGNALS]
    if not rows:
        return pd.DataFrame(columns=cols).rename_axis("item_id")
    return pd.DataFrame.from_dict(rows, orient="index")[cols].rename_axis("item_id")
