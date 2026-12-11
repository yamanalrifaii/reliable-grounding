"""Pillar 1: benchmark re-evaluation (plan Sec. 7, 9).

* :func:`audit_table` - Table 1: subset sizes and per-flag exposure under the package flags and
  under rule V (Sec. 2.3-2.5), colour-restorable items per subset (Sec. 2.7, when the restorable
  set is given), mis-scaled targets per source family (Sec. 2.2).
* :func:`metric_table` - Table 2: Dice / IoU / upstream and paper-definition pDice x 100 per model
  and subset with 95% volume-cluster bootstrap CIs (Sec. 7, 9.2), item-weighted (primary) and
  volume-weighted Dice (sensitivity), failure rates. Mask-only models get IoU from the tight box
  of their mask (:func:`mask_box_iou`, Sec. 7).
* :func:`h1` - did MedReasoner learn the scaling rule? Robust slope by stratum (Sec. 9.1).
* :func:`h2` - rankings full vs ``clean_shared_strict``: Kendall tau-b, pairwise differences, lead
  and its change, within-cell re-weighted contrasts, the headline/erratum decision (Sec. 9.2);
  :func:`leakage_benefit` (mechanism).
* :func:`oracle_gap` (Sec. 9.3) and :func:`colour_differences` (Sec. 9.4, descriptive).

Every interval is a 95% percentile volume-cluster bootstrap with B = 2,000 (Sec. 7, 13), seeded
per replicate (``default_rng(20261104 + 10_000 + b)``). Failures score 0 (Sec. 6.2): an item
without a score row, or a NaN box/point metric of a model that emits boxes/points, counts as 0, as
MedReasoner's ``statistic.py`` averages (``benchmark.score.medreasoner_mean``).
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from benchmark.metrics import box_iou, disc_dice_from_pdice, tight_box
from rgcal.clusters import cluster_weights, encode
from rgcal.evaluate import cluster_bootstrap
from rgcal.groups import GROUP6
from rgcal.predictions import Run, load_mask

from .plan import (
    B_BOOT,
    H1_LEARNED_BETA,
    H1_LEARNED_LB,
    H1_MIN_LOG_FACTOR,
    H1_NOT_LEARNED_UB,
    H2_GAP_FLOOR,
    H2_GAP_FRACTION,
    IMAGE_SIZE,
    PLAN_SEED,
    RANKING_SUBSET,
)
from .stats import kendall_tau_b, nanmean

__all__ = [
    "AUDIT_SUBSETS",
    "AUDIT_FLAGS",
    "COLOUR_SUBSETS",
    "audit_table",
    "mis_scaled_table",
    "mask_box_iou",
    "metric_frame",
    "metric_table",
    "h1_boxes",
    "h1_axes",
    "h1",
    "h1_decision",
    "cell_composition",
    "h2",
    "h2_decision",
    "leakage_benefit",
    "target_rankings",
    "oracle_gap",
    "colour_differences",
]

AUDIT_SUBSETS: tuple[str, ...] = (
    "full", "MedReasoner_trainvol_removed", "clean_MedReasoner", "clean_MedPLIB", "clean_BiomedParse",
    "clean_shared_strict", "mis_scaled", "clean_MedReasoner_novideo", "clean_shared_strict_novideo",
)
AUDIT_FLAGS: tuple[str, ...] = (
    "umrg_train_same_volume", "mecovqa_same_volume", "mecovqa_exact_image", "mecovqa_grounding_volume",
    "lingshu_source_dataset", "unibiomed_dataset_exposed", "biomedparse_split_unverified",
)
#: Subsets of the colour rows of Table 1 (restorable items per subset; Sec. 2.7).
COLOUR_SUBSETS: tuple[str, ...] = ("full", "clean_shared_strict", "clean_MedReasoner", "clean_MedPLIB",
                                   "clean_BiomedParse")
METRICS: tuple[str, ...] = ("dice", "iou", "pdice", "pdice_paper")


# ------------------------------------------------------------------------------------- Table 1


def _n_cal(df: pd.DataFrame) -> int:
    return int((df.groupby("group6")["volume_group"].nunique() // 2).sum()) if len(df) else 0


def audit_table(items_v: pd.DataFrame, items_pkg: pd.DataFrame, *, restorable: Collection[str] | None = None,
                restorable_label: str = "colour_restorable") -> pd.DataFrame:
    """Table 1 (Sec. 2): for every evaluation subset and exposure flag, items and volume groups
    under the package flags (audit grouping) and under rule V, and the rule-V calibration size
    ``sum_c floor(G_c / 2)`` (Sec. 2.4).

    ``restorable`` (item IDs of the colour-restorable items, Sec. 2.7) adds ``kind = "colour"``
    rows: items and volume groups of ``restorable & subset`` for each of :data:`COLOUR_SUBSETS`.
    ``items.jsonl`` has no restorable column, so the caller supplies the set
    (:func:`analysis.run_all.run_all` uses the items of the colour runs)."""
    rows = []
    for kind, names in (("subset", AUDIT_SUBSETS), ("flag", AUDIT_FLAGS)):
        for name in names:
            row: dict[str, Any] = {"kind": kind, "name": name}
            for tag, df in (("package", items_pkg), ("rule_v", items_v)):
                if name not in df.columns:
                    row[f"{tag}_items"] = row[f"{tag}_groups"] = np.nan
                    continue
                part = df[df[name].astype(bool)]
                row[f"{tag}_items"] = int(len(part))
                row[f"{tag}_groups"] = int(part["volume_group"].nunique())
            if kind == "subset" and name in items_v.columns:
                row["rule_v_n_cal"] = _n_cal(items_v[items_v[name].astype(bool)])
            rows.append(row)
    if restorable is not None:
        keep = {str(i) for i in restorable}
        for name in COLOUR_SUBSETS:
            row = {"kind": "colour", "name": f"{restorable_label} & {name}"}
            for tag, df in (("package", items_pkg), ("rule_v", items_v)):
                m = df["item_id"].astype(str).isin(keep)
                if name != "full":
                    if name not in df.columns:
                        row[f"{tag}_items"] = row[f"{tag}_groups"] = np.nan
                        continue
                    m &= df[name].astype(bool)
                row[f"{tag}_items"] = int(m.sum())
                row[f"{tag}_groups"] = int(df.loc[m, "volume_group"].nunique())
            rows.append(row)
    return pd.DataFrame(rows)


def mis_scaled_table(items_v: pd.DataFrame) -> pd.DataFrame:
    """Mis-scaled targets per source family and ``clean_MedReasoner`` stratum (Sec. 2.2, 9.1)."""
    ms = items_v[items_v["mis_scaled"].astype(bool)]
    out = ms.groupby(["source_family", "clean_MedReasoner"]).agg(items=("item_id", "size"),
                                                                 groups=("volume_group", "nunique")).reset_index()
    return out.rename(columns={"clean_MedReasoner": "clean_stratum"})


# ------------------------------------------------------------------------------------- Table 2


def mask_box_iou(run: Run, items: pd.DataFrame) -> pd.Series:
    """IoU (MedReasoner's ``compute_iou``) of the tight box of each greedy mask against the
    corrected ``gt_box`` (and ``gt_box_released``), for models that emit no box (Sec. 7: "models
    without a box use the tight box of their predicted mask (empty -> 0)"). Returns a frame
    indexed by ``item_id`` with ``iou_corrected`` / ``iou_released``."""
    recs = run.records[run.records["sample_idx"] == 0]
    gt = items.set_index("item_id")
    rows = {}
    for _, rec in recs.iterrows():
        iid = str(rec["item_id"])
        if iid not in gt.index:
            continue
        path = rec["mask_path"]
        m = None if (isinstance(rec.get("error"), str) or not isinstance(path, str)) else load_mask(run.run_dir, path)
        box = tight_box(m) if m is not None else None
        if box is None:
            rows[iid] = (0.0, 0.0)
        else:
            rows[iid] = (box_iou(box, gt.at[iid, "gt_box"]), box_iou(box, gt.at[iid, "gt_box_released"]))
    return pd.DataFrame.from_dict(rows, orient="index", columns=["iou_corrected", "iou_released"])


def metric_frame(scores: pd.DataFrame, items: pd.DataFrame, *, box_iou_from_masks: pd.DataFrame | None = None
                 ) -> pd.DataFrame:
    """Per-item pillar-1 metrics of one model on every item of ``items``: ``dice``, ``iou``
    (corrected), ``iou_released``, ``pdice`` (upstream, corrected), ``pdice_released``,
    ``pdice_paper`` (disc Dice), ``failed`` (no non-empty mask). Missing rows and NaN box/point
    metrics of a box/point model count as 0 (Sec. 6.2); a model with no box/point output at all has
    NaN there (or the mask-box IoU when given)."""
    s = scores.reindex(items["item_id"].astype(str))
    out = pd.DataFrame(index=s.index)
    out["dice"] = s["dice"].astype(float).fillna(0.0)
    out["failed"] = (s["mask_status"] != "ok") if "mask_status" in s else s["dice"].isna()
    emits_box = "box_status" in s and bool((s["box_status"].fillna("missing") != "missing").any())
    emits_pts = "points_status" in s and bool((s["points_status"].fillna("missing") != "missing").any())
    for col, src in (("iou", "iou_corrected"), ("iou_released", "iou_released")):
        if emits_box:
            out[col] = s[src].astype(float).fillna(0.0)
        elif box_iou_from_masks is not None:
            out[col] = box_iou_from_masks.reindex(s.index)[src].astype(float).fillna(0.0)
        else:
            out[col] = np.nan
    for col, src in (("pdice", "pdice_corrected"), ("pdice_released", "pdice_released")):
        out[col] = s[src].astype(float).fillna(0.0) if emits_pts else np.nan
    out["pdice_paper"] = out["pdice"].map(lambda v: disc_dice_from_pdice(v) if np.isfinite(v) else np.nan)
    return out


def metric_table(frames: Mapping[str, pd.DataFrame], items: pd.DataFrame, subsets: Sequence[str] = ("full", RANKING_SUBSET),
                 *, B: int = B_BOOT, seed: int = PLAN_SEED, item_mask: NDArray[np.bool_] | None = None,
                 label: str | None = None) -> pd.DataFrame:
    """Table 2 rows: per model (key of ``frames``, a :func:`metric_frame`), subset and metric, the
    item-weighted mean x 100 with a 95% volume-cluster bootstrap CI (resampling the subset's volume
    groups), plus the volume-weighted Dice (sensitivity, Sec. 7) and the failure rate.
    ``item_mask`` further restricts the items (e.g. BiomedParse's mapped items)."""
    rows = []
    models = list(frames)
    for sub in subsets:
        m = np.ones(len(items), dtype=bool) if sub == "full" else items[sub].to_numpy(dtype=bool, copy=True)
        if item_mask is not None:
            m &= item_mask
        part = items[m]
        if part.empty:
            continue
        ids = part["item_id"].astype(str)
        cl = part["cluster"].to_numpy()
        w = cluster_weights(cl)
        cols, names = [], []
        for mod in models:
            f = frames[mod].reindex(ids)
            for met in (*METRICS, "failed"):
                cols.append(f[met].astype(float).to_numpy(dtype=float))
                names.append((mod, "failure_rate" if met == "failed" else met))
        mat = np.column_stack(cols)
        live = np.isfinite(mat).any(axis=0)  # metrics a model has (no IoU / pDice for mask-only models)
        est = np.full(mat.shape[1], np.nan)
        lo, hi = est.copy(), est.copy()
        if live.any():
            bs = cluster_bootstrap(lambda x: nanmean(x, axis=0) * 100.0, cl, mat[:, live], n_boot=int(B), seed=int(seed))
            est[live], lo[live], hi[live] = bs.estimate, bs.lower, bs.upper
        base = {"subset": sub if label is None else f"{sub} ({label})", "n_items": int(len(part)),
                "n_groups": int(encode(cl)[1].size)}
        for j, (mod, met) in enumerate(names):
            rows.append({"model": mod, **base, "metric": met, "mean_x100": float(est[j]), "ci_low": float(lo[j]),
                         "ci_high": float(hi[j])})
        for mod in models:  # volume-weighted Dice: sensitivity analysis (Sec. 7), point estimate
            d = frames[mod].reindex(ids)["dice"].to_numpy(dtype=float)
            rows.append({"model": mod, **base, "metric": "dice_vw", "mean_x100": float((w * d).sum() / w.sum() * 100.0),
                         "ci_low": np.nan, "ci_high": np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ H1


def h1_boxes(records: pd.DataFrame, items: pd.DataFrame, *, clean_col: str = "clean_MedReasoner") -> pd.DataFrame:
    """Per item: the greedy box MedReasoner emitted (``x_pred_box_raw`` when present, else
    ``pred_box``; Sec. 9.1), its centre, the corrected ``gt_box`` centre, the rule factor per axis
    and the stratum columns."""
    r0 = records[records["sample_idx"] == 0].set_index("item_id")
    rows = []
    for _, it in items.iterrows():
        iid = str(it["item_id"])
        box = None
        if iid in r0.index:
            rec = r0.loc[iid]
            sig = rec["signals"] if isinstance(rec["signals"], dict) else {}
            raw = sig.get("x_pred_box_raw")
            cand = raw if isinstance(raw, list) else rec["pred_box"]
            if isinstance(cand, list) and len(cand) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v)
                                                                 for v in cand):
                box = [float(v) for v in cand]
        gb = it["gt_box"]
        f = it["scale_factor"] if isinstance(it["scale_factor"], (list, tuple, np.ndarray)) else None
        rows.append({
            "item_id": iid, "cluster": it["cluster"], "group": it["group"], "source_family": it["source_family"],
            "mis_scaled": bool(it["mis_scaled"]), "clean": bool(it[clean_col]), "has_box": box is not None,
            "pred_cx": (box[0] + box[2]) / 2 if box else np.nan, "pred_cy": (box[1] + box[3]) / 2 if box else np.nan,
            "true_cx": (gb[0] + gb[2]) / 2, "true_cy": (gb[1] + gb[3]) / 2,
            "fx": float(f[0]) if f is not None else np.nan, "fy": float(f[1]) if f is not None else np.nan,
            "out_of_image": bool(box is not None and max(box) > IMAGE_SIZE),
        })
    return pd.DataFrame(rows)


def h1_axes(boxes: pd.DataFrame, *, require_factor: bool = True) -> pd.DataFrame:
    """Long table, one row per (item, axis): ``r = ln(c_pred / c_true)``, ``g = ln f`` and flags.
    With ``require_factor`` only axes with ``|ln f| >= ln 1.05`` are kept (Sec. 9.1); ``valid`` is
    False for a missing box or a non-positive centre (dropped and counted)."""
    rows = []
    for ax in ("x", "y"):
        p, t = boxes[f"pred_c{ax}"].to_numpy(dtype=float), boxes[f"true_c{ax}"].to_numpy(dtype=float)
        f = boxes[f"f{ax}"].to_numpy(dtype=float)
        valid = np.isfinite(p) & (p > 0) & (t > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(valid, np.log(np.where(valid, p, 1.0) / np.where(t > 0, t, 1.0)), np.nan)
            g = np.log(f)
        part = boxes[["item_id", "cluster", "clean", "mis_scaled", "group"]].assign(axis=ax, r=r, g=g, valid=valid)
        rows.append(part)
    long = pd.concat(rows, ignore_index=True)
    if require_factor:
        long = long[np.isfinite(long["g"]) & (np.abs(long["g"]) >= H1_MIN_LOG_FACTOR - 1e-12)]
    return long.reset_index(drop=True)


def _median_ratio(r: NDArray[np.float64], g: NDArray[np.float64]) -> float:
    return float(np.median(r / g)) if r.size else float("nan")


def _median(x: NDArray[np.float64]) -> float:
    return float(np.median(x)) if x.size else float("nan")


def _stratum_stats(long: pd.DataFrame, B: int, seed: int) -> dict[str, Any]:
    ok = long[long["valid"]]
    out = {"n_items": int(long["item_id"].nunique()), "n_groups": int(long["cluster"].nunique()),
           "n_axes": int(len(ok)), "n_axes_dropped": int((~long["valid"]).sum())}
    if ok.empty:
        return {**out, "beta": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    bs = cluster_bootstrap(_median_ratio, ok["cluster"].to_numpy(), ok["r"].to_numpy(dtype=float),
                           ok["g"].to_numpy(dtype=float), n_boot=int(B), seed=int(seed))
    return {**out, "beta": float(bs.estimate[0]), "ci_low": float(bs.lower[0]), "ci_high": float(bs.upper[0])}


def h1_decision(clean: Mapping[str, float], leaked: Mapping[str, float]) -> str:
    """Sec. 9.1: "learned the rule" if the clean stratum has beta >= 0.5 and CI lower bound > 0.25;
    "reproduces training targets only" if the leaked stratum meets that and the clean one does
    not; "did not learn" if the clean CI upper bound < 0.25; otherwise "inconclusive" (the
    second rule is checked before the third; see ``docs/amendments_pending/analysis.md``)."""
    def meets(s: Mapping[str, float]) -> bool:
        return bool(np.isfinite(s["beta"]) and s["beta"] >= H1_LEARNED_BETA and s["ci_low"] > H1_LEARNED_LB)

    if meets(clean):
        return "learned_the_rule"
    if meets(leaked):
        return "reproduces_training_targets_only"
    if np.isfinite(clean["ci_high"]) and clean["ci_high"] < H1_NOT_LEARNED_UB:
        return "did_not_learn"
    return "inconclusive"


def _risk_diff(flag: NDArray[np.float64], mis: NDArray[np.float64]) -> float:
    a, b = flag[mis > 0], flag[mis == 0]
    return float(a.mean() - b.mean()) if a.size and b.size else float("nan")


def h1(boxes: pd.DataFrame, *, scores: pd.DataFrame | None = None, dice: pd.Series | None = None,
       B: int = B_BOOT, seed: int = PLAN_SEED) -> tuple[pd.DataFrame, dict[str, Any], dict[str, pd.DataFrame]]:
    """H1 (Sec. 9.1) from :func:`h1_boxes` of MedReasoner-Soft.

    Robust slope ``beta = median over (item, axis) of r / g`` on the mis-scaled items with
    ``|ln f| >= ln 1.05``, per stratum (clean = mis-scaled and ``clean_MedReasoner``; leaked =
    mis-scaled and not clean; pooled), with 95% volume-cluster bootstrap CIs (B = 2,000).
    Secondary: (i) the share of boxes with a coordinate > 840 on mis-scaled vs correctly-scaled
    items per stratum (risk difference with CI); (ii) the paired median of IoU(pred, released) -
    IoU(pred, corrected) on the mis-scaled items (needs ``scores``); (iii) the median ``r`` on
    correctly-scaled items (control); (iv) Dice of mis-scaled vs other items within each source
    family (exploratory; needs ``dice``).
    Returns ``(strata table, decision record, secondary tables)``.
    """
    ms = boxes[boxes["mis_scaled"]]
    long = h1_axes(ms)
    strata = {"clean": long[long["clean"]], "leaked": long[~long["clean"]], "pooled": long}
    stats_ = {k: _stratum_stats(v, B, seed) for k, v in strata.items()}
    tab = pd.DataFrame([{"stratum": k, **v} for k, v in stats_.items()])
    decision = h1_decision(stats_["clean"], stats_["leaked"])
    sec: dict[str, pd.DataFrame] = {}
    # (i) out-of-image boxes
    rows = []
    for name, m in (("clean", boxes["clean"]), ("leaked", ~boxes["clean"]), ("pooled", pd.Series(True, index=boxes.index))):
        part = boxes[m & boxes["has_box"]]
        if part.empty or part["mis_scaled"].nunique() < 2:
            continue
        flag = part["out_of_image"].astype(float).to_numpy()
        mis = part["mis_scaled"].astype(float).to_numpy()
        bs = cluster_bootstrap(_risk_diff, part["cluster"].to_numpy(), flag, mis, n_boot=int(B), seed=int(seed))
        rows.append({"stratum": name, "share_mis_scaled": float(flag[mis > 0].mean()),
                     "share_correct": float(flag[mis == 0].mean()), "risk_difference": float(bs.estimate[0]),
                     "ci_low": float(bs.lower[0]), "ci_high": float(bs.upper[0]),
                     "n_mis_scaled": int((mis > 0).sum()), "n_correct": int((mis == 0).sum())})
    sec["out_of_image"] = pd.DataFrame(rows)
    # (ii) released - corrected IoU on the mis-scaled items
    if scores is not None and {"iou_released", "iou_corrected"} <= set(scores.columns):
        s = scores.reindex(ms["item_id"])
        diff = (s["iou_released"].astype(float).fillna(0.0) - s["iou_corrected"].astype(float).fillna(0.0)).to_numpy()
        bs = cluster_bootstrap(_median, ms["cluster"].to_numpy(), diff, n_boot=int(B), seed=int(seed))
        sec["iou_released_minus_corrected"] = pd.DataFrame([{"n_items": int(diff.size), "median": float(bs.estimate[0]),
                                                             "ci_low": float(bs.lower[0]), "ci_high": float(bs.upper[0]),
                                                             "mean": float(diff.mean())}])
    # (iii) control on correctly-scaled items
    ctrl = h1_axes(boxes[~boxes["mis_scaled"]], require_factor=False)
    ctrl = ctrl[ctrl["valid"]]
    if len(ctrl):
        bs = cluster_bootstrap(_median, ctrl["cluster"].to_numpy(), ctrl["r"].to_numpy(dtype=float), n_boot=int(B),
                               seed=int(seed))
        sec["control_median_r"] = pd.DataFrame([{"n_axes": int(len(ctrl)), "median_r": float(bs.estimate[0]),
                                                 "ci_low": float(bs.lower[0]), "ci_high": float(bs.upper[0])}])
    # (iv) Dice within source families
    if dice is not None:
        d = boxes.assign(dice=dice.reindex(boxes["item_id"]).to_numpy(dtype=float))
        fam = d.groupby("source_family")["mis_scaled"].nunique()
        both = fam.index[fam > 1]
        sec["dice_by_family"] = (d[d["source_family"].isin(both)].groupby(["source_family", "mis_scaled"])
                                 .agg(n_items=("item_id", "size"), mean_dice=("dice", "mean")).reset_index())
    rec = {"decision": decision, "strata": {k: {kk: (None if isinstance(vv, float) and not np.isfinite(vv) else vv)
                                                for kk, vv in v.items()} for k, v in stats_.items()},
           "items_without_box": int((~ms["has_box"]).sum()), "B": int(B)}
    return tab, rec, sec


# ------------------------------------------------------------------------------------------ H2


def cell_composition(items_full: pd.DataFrame) -> dict[str, float]:
    """Full-test group6 item shares (Sec. 9.2: CT 0.324, MRI 0.275, XR+MG 0.141,
    ENDO+DERM+FUNDUS+OCT 0.140, PATH 0.067, US 0.054)."""
    share = items_full["group6"].value_counts(normalize=True)
    return {c: float(share.get(c, 0.0)) for c in GROUP6}


def _lead(means: NDArray[np.float64], primary: int, others: NDArray[np.int64]) -> float:
    return float(means[primary] - means[others].max()) if others.size else float("nan")


def _h2_stat(D: NDArray[np.float64], clean: NDArray[np.float64], cell: NDArray[np.float64], *, weights: NDArray[np.float64],
             primary: int, others: NDArray[np.int64], pairs: Sequence[tuple[int, int]]) -> NDArray[np.float64]:
    """Vector statistic of H2 on one (re)sample: means (full, clean, clean re-weighted to the full
    composition), leads and their changes, and pairwise differences on each; Dice points."""
    c = clean > 0
    mf = D.mean(axis=0) * 100.0
    mc = D[c].mean(axis=0) * 100.0 if c.any() else np.full(D.shape[1], np.nan)
    cell_means = []
    for k in range(weights.size):
        mk = c & (cell == k)
        cell_means.append(D[mk].mean(axis=0) * 100.0 if mk.any() else np.full(D.shape[1], np.nan))
    cm = np.vstack(cell_means)
    wk = weights / weights.sum()
    mw = (wk[:, None] * cm).sum(axis=0) if np.isfinite(cm[wk > 0]).all() else np.full(D.shape[1], np.nan)
    lf, lc, lw = _lead(mf, primary, others), _lead(mc, primary, others), _lead(mw, primary, others)
    pf = [mf[i] - mf[j] for i, j in pairs]
    pc = [mc[i] - mc[j] for i, j in pairs]
    pw = [mw[i] - mw[j] for i, j in pairs]
    return np.concatenate([mf, mc, mw, [lf, lc, lw, lc - lf, lw - lf], pf, pc, pw])


def h2_decision(pairs_tab: pd.DataFrame, lead: Mapping[str, float]) -> dict[str, Any]:
    """Sec. 9.2 headline/erratum rule from the pairwise table and the lead statistics.

    (a) confirmed reversal: a pair with full CI above 0 and clean CI below 0 (raw), and the same
    pair also below 0 on the within-cell re-weighted clean contrast; (b) confirmed gap change:
    ``|Delta lead| >= max(0.5 |lead_full|, 2.0)`` with a CI excluding 0, raw and within-cell, with
    the same sign. "headline" if (a) or (b) holds for both contrasts; "explained_by_composition"
    if one holds on the raw contrast only; else "erratum".
    """
    def rev(row: pd.Series, clean: str) -> bool:
        return bool(row["full_ci_low"] > 0 and row[f"{clean}_ci_high"] < 0) or \
            bool(row["full_ci_high"] < 0 and row[f"{clean}_ci_low"] > 0)

    a_raw = [f"{r['a']} vs {r['b']}" for _, r in pairs_tab.iterrows() if rev(r, "clean")]
    a_both = [f"{r['a']} vs {r['b']}" for _, r in pairs_tab.iterrows() if rev(r, "clean") and rev(r, "clean_w")]
    floor = max(H2_GAP_FRACTION * abs(lead["lead_full"]), H2_GAP_FLOOR) if np.isfinite(lead["lead_full"]) else np.nan

    def gap(d: float, lo: float, hi: float) -> bool:
        return bool(np.isfinite(d) and np.isfinite(floor) and abs(d) >= floor and (lo > 0 or hi < 0))

    b_raw = gap(lead["dlead"], lead["dlead_ci_low"], lead["dlead_ci_high"])
    b_w = gap(lead["dlead_w"], lead["dlead_w_ci_low"], lead["dlead_w_ci_high"])
    b_both = b_raw and b_w and np.sign(lead["dlead"]) == np.sign(lead["dlead_w"])
    if a_both or b_both:
        verdict = "headline"
    elif a_raw or b_raw:
        verdict = "explained_by_composition"
    else:
        verdict = "erratum"
    return {"decision": verdict, "a_reversal_raw": a_raw, "a_reversal_both": a_both, "b_gap_raw": b_raw,
            "b_gap_within_cell": b_w, "b_gap_both": bool(b_both), "gap_threshold": floor,
            "primary_leads_on_full": bool(np.isfinite(lead["lead_full"]) and lead["lead_full"] > 0)}


def h2(dice: pd.DataFrame, items: pd.DataFrame, *, primary: str, medreasoner: Sequence[str] = (),
       subset: str = RANKING_SUBSET, weights: Mapping[str, float] | None = None, B: int = B_BOOT,
       seed: int = PLAN_SEED) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """H2 (Sec. 9.2) on the ranked models.

    ``dice`` holds one column per ranked model (greedy Dice, failures 0) indexed by ``item_id``;
    ``items`` is the full rule-V item table (``cluster``, ``group6``, ``subset``). ``primary`` is
    MedReasoner-Soft; ``medreasoner`` lists every MedReasoner column (excluded from the lead's
    "best other model"). Within-cell contrast: clean-subset means re-weighted to ``weights``
    (default: the full-test group6 composition). Bootstrap: volumes resampled from ``full``, both
    subsets recomputed on each resample (B = 2,000).

    Returns ``(model table, pairwise table, decision record)``.
    """
    models = list(dice.columns)
    p = models.index(primary)
    others = np.array([i for i, m in enumerate(models) if m not in set(medreasoner) | {primary}], dtype=np.int64)
    pairs = list(combinations(range(len(models)), 2))
    it = items.reset_index(drop=True)
    D = dice.reindex(it["item_id"].astype(str)).fillna(0.0).to_numpy(dtype=float)
    clean = it[subset].astype(bool).to_numpy().astype(float)
    cells = list(GROUP6)
    cell = it["group6"].map({c: i for i, c in enumerate(cells)}).to_numpy(dtype=float)
    comp = weights or cell_composition(it)
    w = np.array([comp.get(c, 0.0) for c in cells])

    def stat(D_: NDArray[np.float64], c_: NDArray[np.float64], k_: NDArray[np.float64]) -> NDArray[np.float64]:
        return _h2_stat(D_, c_, k_, weights=w, primary=p, others=others, pairs=pairs)

    bs = cluster_bootstrap(stat, it["cluster"].to_numpy(), D, clean, cell, n_boot=int(B), seed=int(seed))
    M, P = len(models), len(pairs)
    est, lo, hi = bs.estimate, bs.lower, bs.upper

    def blk(i: int) -> slice:
        return slice(i * M, (i + 1) * M)

    mtab = pd.DataFrame({"model": models,
                         "dice_full": est[blk(0)], "full_ci_low": lo[blk(0)], "full_ci_high": hi[blk(0)],
                         "dice_clean": est[blk(1)], "clean_ci_low": lo[blk(1)], "clean_ci_high": hi[blk(1)],
                         "dice_clean_w": est[blk(2)], "clean_w_ci_low": lo[blk(2)], "clean_w_ci_high": hi[blk(2)]})
    mtab["rank_full"] = mtab["dice_full"].rank(ascending=False, method="min").astype(int)
    mtab["rank_clean"] = mtab["dice_clean"].rank(ascending=False, method="min").astype(int)
    mtab["rank_clean_w"] = mtab["dice_clean_w"].rank(ascending=False, method="min").astype(int)
    off = 3 * M
    lead = {"lead_full": float(est[off]), "lead_clean": float(est[off + 1]), "lead_clean_w": float(est[off + 2]),
            "dlead": float(est[off + 3]), "dlead_ci_low": float(lo[off + 3]), "dlead_ci_high": float(hi[off + 3]),
            "dlead_w": float(est[off + 4]), "dlead_w_ci_low": float(lo[off + 4]), "dlead_w_ci_high": float(hi[off + 4]),
            "lead_full_ci": [float(lo[off]), float(hi[off])], "lead_clean_ci": [float(lo[off + 1]), float(hi[off + 1])]}
    off += 5
    prow = []
    for q, (i, j) in enumerate(pairs):
        prow.append({"a": models[i], "b": models[j],
                     "full": float(est[off + q]), "full_ci_low": float(lo[off + q]), "full_ci_high": float(hi[off + q]),
                     "clean": float(est[off + P + q]), "clean_ci_low": float(lo[off + P + q]),
                     "clean_ci_high": float(hi[off + P + q]), "clean_w": float(est[off + 2 * P + q]),
                     "clean_w_ci_low": float(lo[off + 2 * P + q]), "clean_w_ci_high": float(hi[off + 2 * P + q])})
    ptab = pd.DataFrame(prow)
    dec = h2_decision(ptab, lead)
    dec.update({"kendall_tau_b_full_vs_clean": kendall_tau_b(mtab["dice_full"], mtab["dice_clean"]),
                "kendall_tau_b_full_vs_clean_w": kendall_tau_b(mtab["dice_full"], mtab["dice_clean_w"]),
                "lead": lead, "subset": subset, "models": models, "primary": primary,
                "composition": {c: float(x) for c, x in zip(cells, w)}, "B": int(B),
                "n_items_full": int(len(it)), "n_items_clean": int(clean.sum())})
    return mtab, ptab, dec


def leakage_benefit(dice: pd.Series, items: pd.DataFrame, clean_col: str | None, *, B: int = B_BOOT,
                    seed: int = PLAN_SEED) -> dict[str, float]:
    """Mechanism (Sec. 9.2): mean Dice on the model's leaked items minus on its clean items within
    each group6 cell, averaged with weights = leaked counts per cell (cells with both kinds), x 100,
    with a volume-cluster bootstrap CI. NaN for a model without a clean flag."""
    if clean_col is None:
        return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_leaked": 0}
    it = items.reset_index(drop=True)
    d = dice.reindex(it["item_id"].astype(str)).fillna(0.0).to_numpy(dtype=float)
    leaked = (~it[clean_col].astype(bool)).to_numpy().astype(float)
    cell = it["group6"].map({c: i for i, c in enumerate(GROUP6)}).to_numpy(dtype=float)

    def stat(d_: NDArray[np.float64], l_: NDArray[np.float64], c_: NDArray[np.float64]) -> float:
        num = den = 0.0
        for k in range(len(GROUP6)):
            lk, ck = (c_ == k) & (l_ > 0), (c_ == k) & (l_ == 0)
            if lk.any() and ck.any():
                num += lk.sum() * (d_[lk].mean() - d_[ck].mean())
                den += lk.sum()
        return num / den * 100.0 if den else float("nan")

    bs = cluster_bootstrap(stat, it["cluster"].to_numpy(), d, leaked, cell, n_boot=int(B), seed=int(seed))
    return {"estimate": float(bs.estimate[0]), "ci_low": float(bs.lower[0]), "ci_high": float(bs.upper[0]),
            "n_leaked": int(leaked.sum())}


def target_rankings(frames: Mapping[str, pd.DataFrame], items: pd.DataFrame,
                    subsets: Sequence[str] = ("full", RANKING_SUBSET), *,
                    ranked: Sequence[str] | None = None) -> pd.DataFrame:
    """Mechanism (Sec. 9.2): mean IoU and upstream pDice x 100 with released vs corrected targets
    per model and subset, and the rank under each among the ``ranked`` models (default: every key
    of ``frames``). Other models (references such as the oracle, Sec. 9.3) get a row with
    ``ranked = False`` and no rank."""
    rank_set = set(frames) if ranked is None else set(ranked)
    rows = []
    for sub in subsets:
        m = np.ones(len(items), dtype=bool) if sub == "full" else items[sub].astype(bool).to_numpy()
        ids = items.loc[m, "item_id"].astype(str)
        for mod, f in frames.items():
            g = f.reindex(ids)
            rows.append({"model": mod, "subset": sub, "ranked": mod in rank_set,
                         "iou_corrected": float(g["iou"].mean() * 100),
                         "iou_released": float(g["iou_released"].mean() * 100),
                         "pdice_corrected": float(g["pdice"].mean() * 100),
                         "pdice_released": float(g["pdice_released"].mean() * 100)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    for col in ("iou_corrected", "iou_released", "pdice_corrected", "pdice_released"):
        out[f"rank_{col}"] = out[col].where(out["ranked"]).groupby(out["subset"]).rank(ascending=False, method="min")
    return out


def oracle_gap(primary: pd.Series, oracle: pd.Series, items: pd.DataFrame, subsets: Sequence[str] = ("full", RANKING_SUBSET),
               *, B: int = B_BOOT, seed: int = PLAN_SEED) -> pd.DataFrame:
    """Sec. 9.3: oracle Dice - MedReasoner Dice (x 100) per subset and group6 cell, the
    "reasoning/localisation gap", with volume-cluster bootstrap CIs."""
    rows = []
    for sub in subsets:
        for cell in [*GROUP6, "ALL"]:
            m = np.ones(len(items), dtype=bool) if sub == "full" else items[sub].to_numpy(dtype=bool, copy=True)
            if cell != "ALL":
                m &= (items["group6"] == cell).to_numpy()
            if not m.any():
                continue
            ids = items.loc[m, "item_id"].astype(str)
            gap = (oracle.reindex(ids).fillna(0.0) - primary.reindex(ids).fillna(0.0)).to_numpy(dtype=float)
            bs = cluster_bootstrap(lambda x: float(x.mean() * 100.0), items.loc[m, "cluster"].to_numpy(), gap,
                                   n_boot=int(B), seed=int(seed))
            rows.append({"subset": sub, "cell": cell, "n_items": int(m.sum()), "gap_x100": float(bs.estimate[0]),
                         "ci_low": float(bs.lower[0]), "ci_high": float(bs.upper[0])})
    return pd.DataFrame(rows)


def colour_differences(pairs: Mapping[str, tuple[pd.Series, pd.Series]], items: pd.DataFrame,
                       item_sets: Mapping[str, NDArray[np.bool_]], *, B: int = B_BOOT, seed: int = PLAN_SEED
                       ) -> pd.DataFrame:
    """Sec. 9.4 (descriptive): per model and item set, the paired mean Dice difference
    (colour - grey) x 100 with a 95% volume-cluster bootstrap CI, and each variant's mean Dice.
    ``pairs`` maps a model to its ``(colour, grey)`` Dice series; ``item_sets`` maps a set name to a
    boolean mask over ``items`` (the colour run's items within it are used)."""
    rows = []
    for mod, (col, grey) in pairs.items():
        for name, mask in item_sets.items():
            m = mask & items["item_id"].astype(str).isin(col.index).to_numpy()
            if not m.any():
                continue
            ids = items.loc[m, "item_id"].astype(str)
            c, g = col.reindex(ids).fillna(0.0).to_numpy(dtype=float), grey.reindex(ids).fillna(0.0).to_numpy(dtype=float)
            bs = cluster_bootstrap(lambda a, b: float((a - b).mean() * 100.0), items.loc[m, "cluster"].to_numpy(), c, g,
                                   n_boot=int(B), seed=int(seed))
            rows.append({"model": mod, "item_set": name, "n_items": int(m.sum()),
                         "n_groups": int(items.loc[m, "cluster"].nunique()), "dice_colour": float(c.mean() * 100),
                         "dice_grey": float(g.mean() * 100), "diff_x100": float(bs.estimate[0]),
                         "ci_low": float(bs.lower[0]), "ci_high": float(bs.upper[0])})
    out = pd.DataFrame(rows)
    if len(out):
        for v in ("dice_colour", "dice_grey"):
            out[f"rank_{v}"] = out.groupby("item_set")[v].rank(ascending=False, method="min")
    return out

