"""The plan's abstention signals (Sec. 11.1), oriented so that higher = more confident.

=============  =====================================================================  ==========
Name           Definition (MedReasoner-Soft, greedy output = sample 0)                Role
=============  =====================================================================  ==========
``S_agree``    mean_k Dice(M_0, M_k) over the K sampled chains' joint-prompt masks;  primary
               0 when M_0 is empty (rgcal ``ms_greedy_mean_dice``)
``S_conf``     ``exp(seq_logprob / x_n_tokens)``: geometric-mean token probability    H4
``S_ent``      ``-coord_token_entropy`` (mean "lower" top-20 entropy of the           H4
               coordinate digit tokens)
``S_pace``     ``-(1/8) sum_coord PACE_coord`` (place-aware coordinate entropy)       H4
``S_iou``      ``seg_pred_iou``: MedSAM2's predicted IoU of the kept joint mask       H4
``S_sdc``      Soft Dice Confidence of the kept joint mask (from the saved logits)    secondary
=============  =====================================================================  ==========

Exploratory (Sec. 11.1): ``S_pace_norm`` (PACE with normalised place weights), ``S_pairwise``
(Zenk-style mean pairwise Dice among the K samples, rgcal ``ms_pairwise_dice``), ``S_box``
(mean pairwise IoU of the K + 1 = 9 boxes, greedy and sampled, before the segmenter;
:func:`box_dispersion`), ``S_prompt`` (``seg_prompt_agreement``), ``S_reason_ent``
(``-mean_token_entropy``: mean entropy over all generated tokens of the greedy output, which the
reasoning span dominates; the closest cached quantity to "reasoning-token entropy") and
``S_in_image`` (1 - the out-of-image flag of the greedy box: ``box_out_of_image``, else the same
test on ``pred_box``). The logistic combination of Sec. 11.1 is not implemented
(``docs/amendments_pending/analysis.md``).

PACE (Sec. 11.1)
----------------
For each of the 8 coordinate numbers of the greedy answer, with integer digits ``d_1 .. d_L``
(most significant first) and ``H_l`` the "lower" top-20 entropy of the token carrying digit
``l``: ``PACE_coord = sum_l 10^(L - l) H_l``. A token that carries several digits counts once, at
the most significant digit it carries; fraction digits have places ``-1, -2, ...``. It is read
from the coordinate-token side file of the record (``x_coord_tokens_path``; format
``rg-coord-tokens/1``, ``schema/predictions.md``), whose tokens list, per digit, the coordinate
(0-7) and the place value. :func:`pace_from_tokens` applies the plan literally and the edge cases
of ``docs/amendments_pending/inference.md`` D: a token carrying digits of two coordinates counts
once per coordinate, at that coordinate's most significant digit in it; exponent digits
(``place`` null) and digits of non-coordinate numbers (``coord`` null) are ignored; an answer
whose numbers could not be mapped (``coords_match_parsed`` false) has no S_pace (a signal
failure, not a forced abstention).

The reader is tolerant of format drift: unknown keys are ignored, a missing ``format`` tag is
accepted when the structure matches, and a token without a stored ``entropy`` gets the "lower"
estimate recomputed from its top-k log-probs (:func:`inference.common.entropy.entropy_from_topk`),
as the adapter computes it. A file it cannot interpret gives NaN with a status code (column
``pace_status``), never a guessed value.

SDC (Sec. 11.1)
---------------
``p_i = sigmoid`` of MedSAM2's low-resolution logits of the kept joint mask, upsampled to 840 x 840
bilinearly (:func:`inference.common.masks.upsample_logits`, SAM2's ``postprocess_masks``),
``y_i = 1{p_i > 0.5}``, and ``S_sdc = 2 sum p_i y_i / (sum p_i + sum y_i)`` (0 when both sums are
0; Borges et al.). Logits come from the side file ``x_mask_logits_path`` (Sec. 6.1 (a)).
``sdc_logit_mask_dice`` = Dice(upsampled logits > 0, cached mask) is the data-quality check of
``docs/amendments_pending/inference.md`` C.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from rgcal.predictions import Run, load_mask, load_run, resolve_mask_path, signals_frame
from rgcal.signals import box_iou, multisample_signals, pairwise_dice_matrix

__all__ = [
    "PLAN_SIGNALS",
    "H4_FAMILY",
    "H4_COMPARATORS",
    "PRIMARY_SIGNAL",
    "SECONDARY_SIGNALS",
    "EXPLORATORY_SIGNALS",
    "PLAN_ORIENTATION",
    "COORD_TOKENS_FORMAT",
    "N_COORDS",
    "s_conf",
    "read_coord_tokens",
    "pace_from_tokens",
    "sdc_from_logits",
    "read_mask_logits",
    "multisample_row",
    "box_dispersion",
    "out_of_image",
    "plan_signal_table",
]

PRIMARY_SIGNAL: str = "S_agree"
#: The H4 family (Sec. 11.2): S_agree and its four comparators.
H4_FAMILY: tuple[str, ...] = ("S_agree", "S_conf", "S_ent", "S_pace", "S_iou")
H4_COMPARATORS: tuple[str, ...] = H4_FAMILY[1:]
#: Pre-specified secondary signal, not in the Holm family (Sec. 11.1).
SECONDARY_SIGNALS: tuple[str, ...] = ("S_sdc",)
EXPLORATORY_SIGNALS: tuple[str, ...] = ("S_pace_norm", "S_pairwise", "S_box", "S_prompt", "S_reason_ent", "S_in_image")
PLAN_SIGNALS: tuple[str, ...] = H4_FAMILY + SECONDARY_SIGNALS
#: Every plan signal column is already a confidence (higher = more confident).
PLAN_ORIENTATION: dict[str, int] = {name: +1 for name in PLAN_SIGNALS + EXPLORATORY_SIGNALS}

COORD_TOKENS_FORMAT: str = "rg-coord-tokens/1"
#: bbox x1, y1, x2, y2; points_1 x, y; points_2 x, y.
N_COORDS: int = 8
MASK_SHAPE: tuple[int, int] = (840, 840)


# ---------------------------------------------------------------------------------------- S_conf


def s_conf(seq_logprob: ArrayLike, n_tokens: ArrayLike) -> NDArray[np.float64]:
    """``exp(seq_logprob / x_n_tokens)``, the geometric-mean token probability (Sec. 11.1).

    NaN where either input is missing or ``n_tokens <= 0``.
    """
    lp = np.asarray(seq_logprob, dtype=np.float64)
    n = np.asarray(n_tokens, dtype=np.float64)
    ok = np.isfinite(lp) & np.isfinite(n) & (n > 0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return np.where(ok, np.exp(np.where(ok, lp / np.where(ok, n, 1.0), 0.0)), np.nan)


# ---------------------------------------------------------------------------------------- PACE


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name}")


def read_coord_tokens(path: str | Path) -> dict[str, Any]:
    """Load a coordinate-token side file strictly (NaN/Infinity rejected; must be an object)."""
    text = Path(path).read_text(encoding="utf-8")
    obj = json.loads(text, parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("coordinate-token file must hold a JSON object")
    return obj


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _token_entropy(tok: Mapping[str, Any], k: int | None) -> float | None:
    """The token's stored entropy, else the "lower" estimate from its top-k log-probs (plus the
    generated token when it is outside them), as the adapter computes it; None if impossible."""
    ent = tok.get("entropy")
    if _is_num(ent) and float(ent) >= 0.0:
        return float(ent)
    tops = tok.get("top_logprobs")
    if not isinstance(tops, list) or not tops or not all(_is_num(v) for v in tops):
        return None
    vals = [float(v) for v in tops]
    ids = tok.get("top_token_ids")
    lp = tok.get("logprob")
    if _is_num(lp) and isinstance(ids, list) and tok.get("token_id") not in ids:
        vals.append(float(lp))
    from inference.common.entropy import entropy_from_topk

    return float(entropy_from_topk(vals, k=k if (k is not None and k >= 1) else None, estimator="lower"))


def pace_from_tokens(payload: Mapping[str, Any]) -> tuple[float, float, str]:
    """``(S_pace, S_pace_norm, status)`` from one coordinate-token record (module docstring).

    ``status`` is ``"ok"`` or the reason the signal is undefined (NaN): ``"parse_failed"``,
    ``"coords_unmatched"``, ``"no_coord_tokens"``, ``"no_digit_map"``, ``"no_entropy"``,
    ``"missing_coords"`` (fewer than 8 coordinates carry a digit) or ``"bad_format"``.
    """
    nan = float("nan")
    fmt = payload.get("format")
    tokens = payload.get("tokens")
    if (fmt is not None and fmt != COORD_TOKENS_FORMAT and not str(fmt).startswith("rg-coord-tokens/")) \
            or not isinstance(tokens, list):
        return nan, nan, "bad_format"
    if payload.get("parse_ok") is False:
        return nan, nan, "parse_failed"
    if payload.get("coords_match_parsed") is False:
        return nan, nan, "coords_unmatched"
    if not tokens:
        return nan, nan, "no_coord_tokens"
    k = payload.get("logprob_top_k")
    k = int(k) if _is_int(k) else None
    num = np.zeros(N_COORDS)
    den = np.zeros(N_COORDS)
    seen = np.zeros(N_COORDS, dtype=bool)
    for tok in tokens:
        if not isinstance(tok, Mapping):
            return nan, nan, "bad_format"
        digits = tok.get("digits")
        if not isinstance(digits, list) or not digits:
            return nan, nan, "no_digit_map"
        top_place: dict[int, int] = {}
        for dg in digits:
            if not isinstance(dg, Mapping):
                return nan, nan, "bad_format"
            c, p = dg.get("coord"), dg.get("place")
            if c is None or p is None:
                continue  # digit of a non-coordinate number, or an exponent digit
            if not (_is_int(c) and 0 <= c < N_COORDS and _is_int(p)):
                return nan, nan, "bad_format"
            top_place[c] = max(p, top_place.get(c, p))
        if not top_place:
            continue
        h = _token_entropy(tok, k)
        if h is None:
            return nan, nan, "no_entropy"
        for c, p in top_place.items():
            w = 10.0 ** p
            num[c] += w * h
            den[c] += w
            seen[c] = True
    if not seen.all():
        return nan, nan, "missing_coords"
    pace = float(num.sum() / N_COORDS)
    pace_norm = float((num / den).sum() / N_COORDS)
    return -pace, -pace_norm, "ok"


# ---------------------------------------------------------------------------------------- SDC


def read_mask_logits(path: str | Path) -> NDArray[np.float32]:
    """Load a saved logit map (``.npy``, no pickles); must be a finite 2-D float array."""
    arr = np.load(Path(path), allow_pickle=False)
    if arr.ndim != 2 or arr.dtype.kind != "f":
        raise ValueError(f"mask logits must be a 2-D float array, got {arr.dtype} {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("mask logits contain non-finite values")
    return arr.astype(np.float32, copy=False)


def sdc_from_logits(low_res_logits: ArrayLike, size: tuple[int, int] = MASK_SHAPE,
                    mask: ArrayLike | None = None) -> tuple[float, float]:
    """``(S_sdc, logit_mask_dice)`` from low-resolution logits (module docstring).

    The logits are upsampled to ``size`` with :func:`inference.common.masks.upsample_logits`
    (an array already of shape ``size`` is used as is). ``logit_mask_dice`` is
    Dice(upsampled > 0, ``mask``) (NaN without a mask; 1 when both are empty).
    """
    from inference.common.masks import upsample_logits

    x = np.asarray(low_res_logits, dtype=np.float32)
    up = x if x.shape == tuple(size) else upsample_logits(x, size)
    z = up.astype(np.float64)
    p = 0.5 * (1.0 + np.tanh(0.5 * z))  # sigmoid without overflow
    y = p > 0.5
    sp, sy = float(p.sum()), float(y.sum())
    sdc = 0.0 if sp + sy == 0.0 else 2.0 * float(p[y].sum()) / (sp + sy)
    agree = float("nan")
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        hard = up > 0
        tot = int(hard.sum()) + int(m.sum())
        agree = 1.0 if tot == 0 else 2.0 * int(np.logical_and(hard, m).sum()) / tot
    return sdc, agree


# ------------------------------------------------------------------------------ per-item pass


def _mask_of(run: Run, rec: Mapping[str, Any]) -> NDArray[np.bool_] | None:
    """A record's mask as rgcal reads it (None for errors and null paths)."""
    path = rec.get("mask_path")
    if isinstance(rec.get("error"), str) or not isinstance(path, str):
        return None
    return load_mask(run.run_dir, path)


def multisample_row(greedy: NDArray[np.bool_] | None, samples: Sequence[NDArray[np.bool_] | None],
                    boxes: Sequence[Any] | None = None, points: Sequence[Any] | None = None,
                    shape: tuple[int, int] = MASK_SHAPE) -> dict[str, float]:
    """:func:`rgcal.signals.multisample_signals` plus the inputs of the unanimously-wrong check
    (Sec. 11.6): ``ms_min_pairwise_dice`` (minimum Dice over pairs of the K sampled masks; NaN for
    K < 2) and ``ms_all_nonempty`` (every sampled chain produced a non-empty mask)."""
    out = multisample_signals(greedy, samples, boxes=boxes, points=points, shape=shape)
    filled = [np.zeros(shape, dtype=bool) if m is None else np.asarray(m, dtype=bool) for m in samples]
    k = len(filled)
    if k >= 2:
        dm = pairwise_dice_matrix(filled)
        out["ms_min_pairwise_dice"] = float(dm[np.triu_indices(k, 1)].min())
    else:
        out["ms_min_pairwise_dice"] = float("nan")
    out["ms_all_nonempty"] = float(bool(k) and all(m.any() for m in filled))
    return out


def box_dispersion(boxes: Sequence[Any]) -> float:
    """Mean pairwise IoU (rgcal's :func:`rgcal.signals.box_iou`) of the given boxes (Sec. 11.1:
    "mean pairwise IoU of the 9 boxes, pre-SAM", i.e. the greedy box and the K sampled boxes).
    Missing boxes (``None`` or not 4 finite numbers) are skipped, as rgcal's
    ``ms_box_pairwise_iou`` does; NaN with fewer than two boxes."""
    ok = [[float(v) for v in b] for b in boxes
          if isinstance(b, (list, tuple)) and len(b) == 4 and all(_is_num(v) for v in b)]
    if len(ok) < 2:
        return float("nan")
    return float(np.mean([box_iou(a, b) for a, b in combinations(ok, 2)]))


def out_of_image(box: Any, size: tuple[int, int] = MASK_SHAPE) -> float:
    """1.0 if any coordinate of ``[x1, y1, x2, y2]`` is < 0 or beyond the frame (the test of
    ``inference.common.masks.box_out_of_image``, i.e. the audit's coordinate > 840), 0.0 if not,
    NaN without a box."""
    if not (isinstance(box, (list, tuple)) and len(box) == 4 and all(_is_num(v) for v in box)):
        return float("nan")
    x1, y1, x2, y2 = (float(v) for v in box)
    h, w = size
    return float(min(x1, y1, x2, y2) < 0 or max(x1, x2) > w or max(y1, y2) > h)


def plan_signal_table(
    run: Run | str | Path,
    item_ids: Sequence[str] | None = None,
    *,
    multisample: bool = True,
    side_files: bool = True,
    notes: list[str] | None = None,
) -> pd.DataFrame:
    """Plan signals of one run, one row per item (index ``item_id``).

    Columns: the sample-0 scalar signals of :func:`rgcal.predictions.signals_frame`, the rgcal
    multi-sample signals (``ms_*``) with ``ms_min_pairwise_dice`` / ``ms_all_nonempty``, and the
    oriented plan signals :data:`PLAN_SIGNALS` + :data:`EXPLORATORY_SIGNALS` (NaN where
    unavailable), plus ``pace_status``, ``sdc_status``, ``sdc_logit_mask_dice``,
    ``box_dispersion_9`` (greedy + sampled boxes) and ``greedy_box_out_of_image``. Every side file
    is read through :func:`rgcal.predictions.resolve_mask_path` (relative, inside the run).
    """
    run = run if isinstance(run, Run) else load_run(run)
    notes = notes if notes is not None else []
    recs = run.records
    if item_ids is not None:
        recs = recs[recs["item_id"].isin(set(map(str, item_ids)))]
    base = signals_frame(recs, 0)
    rows: dict[str, dict[str, Any]] = {}
    has_samples = bool((recs["sample_idx"] > 0).any()) if len(recs) else False
    for iid, grp in recs.groupby("item_id", sort=False):
        grp = grp.sort_values("sample_idx")
        g0 = grp[grp["sample_idx"] == 0]
        rec0 = g0.iloc[0] if len(g0) else None
        row: dict[str, Any] = {}
        need_greedy = multisample and has_samples or side_files
        greedy = _mask_of(run, rec0) if (rec0 is not None and need_greedy) else None
        if multisample and has_samples:
            sampled = grp[grp["sample_idx"] > 0]
            samples = [_mask_of(run, r) for _, r in sampled.iterrows()]
            boxes = [r["pred_box"] if isinstance(r["pred_box"], list) else None for _, r in sampled.iterrows()]
            pts = [r["pred_points"] if isinstance(r["pred_points"], list) else None for _, r in sampled.iterrows()]
            row.update(multisample_row(greedy, samples, boxes, pts))
            box0 = rec0["pred_box"] if (rec0 is not None and isinstance(rec0["pred_box"], list)) else None
            row["box_dispersion_9"] = box_dispersion([box0, *boxes])
        if rec0 is not None:
            row["greedy_box_out_of_image"] = out_of_image(rec0["pred_box"])
        sig0 = rec0["signals"] if (rec0 is not None and isinstance(rec0["signals"], dict)) else {}
        row["pace_status"], row["S_pace"], row["S_pace_norm"] = "no_file", np.nan, np.nan
        row["sdc_status"], row["S_sdc"], row["sdc_logit_mask_dice"] = "no_file", np.nan, np.nan
        if side_files and rec0 is not None:
            rel = sig0.get("x_coord_tokens_path")
            if isinstance(rel, str) and rel:
                try:
                    payload = read_coord_tokens(resolve_mask_path(run.run_dir, rel))
                    if payload.get("item_id", iid) != iid or payload.get("sample_idx", 0) != 0:
                        row["pace_status"] = "wrong_record"
                    else:
                        row["S_pace"], row["S_pace_norm"], row["pace_status"] = pace_from_tokens(payload)
                except (OSError, ValueError) as exc:
                    row["pace_status"] = f"unreadable: {type(exc).__name__}"
            lrel = sig0.get("x_mask_logits_path")
            if isinstance(lrel, str) and lrel:
                try:
                    logits = read_mask_logits(resolve_mask_path(run.run_dir, lrel))
                    row["S_sdc"], row["sdc_logit_mask_dice"] = sdc_from_logits(logits, mask=greedy)
                    row["sdc_status"] = "ok"
                except (OSError, ValueError) as exc:
                    row["sdc_status"] = f"unreadable: {type(exc).__name__}"
        rows[str(iid)] = row
    extra = pd.DataFrame.from_dict(rows, orient="index") if rows else pd.DataFrame()
    extra.index.name = "item_id"
    table = base.join(extra, how="outer")
    nan = pd.Series(np.nan, index=table.index)
    col = lambda name: table[name] if name in table else nan  # noqa: E731
    table["S_agree"] = col("ms_greedy_mean_dice")
    table["S_conf"] = s_conf(col("seq_logprob").to_numpy(float), col("x_n_tokens").to_numpy(float))
    table["S_ent"] = -col("coord_token_entropy").astype(float)
    table["S_iou"] = col("seg_pred_iou").astype(float)
    table["S_pairwise"] = col("ms_pairwise_dice")
    table["S_box"] = col("box_dispersion_9")
    table["S_prompt"] = col("seg_prompt_agreement").astype(float)
    table["S_reason_ent"] = -col("mean_token_entropy").astype(float)
    oob = pd.to_numeric(col("box_out_of_image"), errors="coerce").astype(float)
    oob = oob.where(oob.notna(), col("greedy_box_out_of_image").astype(float))
    table["S_in_image"] = 1.0 - oob
    for name in ("S_pace", "S_pace_norm", "S_sdc"):
        if name not in table:
            table[name] = np.nan
    bad = table["pace_status"].fillna("no_file") if "pace_status" in table else None
    if bad is not None:
        counts = bad[bad != "ok"].value_counts()
        if side_files and len(counts) and (bad == "ok").any():
            notes.append(f"{run.model}/{run.run_id}: S_pace undefined for {int(counts.sum())} item(s) "
                         f"({', '.join(f'{k}: {v}' for k, v in counts.items())})")
    return table
