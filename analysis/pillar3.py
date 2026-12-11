"""Pillar 3: signals, groups and shift (plan Sec. 11).

* :func:`h4` - which signal maximises certified coverage: S_agree vs S_conf, S_ent, S_pace, S_iou,
  one-sided nested-bootstrap tests, Holm over 4, the degenerate-case rule (Sec. 11.2).
* :func:`h5` - pooled vs Mondrian: per-cell excess risk ``E_g`` at the pooled threshold,
  one-sided nested-bootstrap tests, Holm over the 6 cells, Mondrian repair (Sec. 11.3).
* :func:`small_cell_pool` - the hierarchical fallback of Sec. 12: cells that cannot certify 50%
  coverage merged into one pool and certified together (a pool-level guarantee).
* :func:`h6_loco` - leave-one-cell-out shift on the deployment half of the held-out cell, Holm over
  6 cells, KS diagnostic (Sec. 11.4); :func:`h6_secondary` (CT + MRI -> the other cells).
* :func:`h6b` - leak -> clean shift within CT and MRI (Sec. 11.4).
* :func:`h6c` - U-MRG-6K super-category shift and its descriptive companions (Sec. 11.4), on
  :func:`rgcal.shift.h6c_population`.
* :func:`h7` - the segmenter's predicted IoU: AUROC per model, paired differences, Holm (Sec. 11.5).
* :func:`unanimously_wrong` - Sec. 11.6.

Operating points follow the H3 fallback (:func:`analysis.pillar2.operating_point`): at the LTT
operating point ``E = mean over answering splits of (realised risk - alpha)``; at the fixed-coverage
fallback ``E = mean of (realised risk at lambda_{0.20} - U_{0.20})`` with ``U`` at ``1 - delta / 10``
(``docs/amendments_pending/rgcal.md`` B2). One-sided tests use the plan's bootstrap p-value
``(1 + #{E* <= 0}) / (B + 1)``; an undefined replicate counts as ``E* <= 0``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from rgcal.calibration import certifiability_table
from rgcal.clusters import cluster_split, cluster_weights, encode, one_per_cluster
from rgcal.evaluate import _split_labels, cluster_bootstrap
from rgcal.ltt import _as_coverages, coverage_grid, deployment_grid, ltt_certify, start_index
from rgcal.pvalues import clopper_pearson_upper, min_calibration_n
from rgcal.seeds import split_rng
from rgcal.shift import h6c_population, score_shift_ks

from .data import confidence
from .engine import (
    ALL,
    PooledArrays,
    _truncate,
    certify_on_grid,
    nested_bootstrap,
    pooled_statistics,
    shift_statistics,
    shift_study,
)
from .pillar2 import Population, _cell_order, operating_point
from .plan import (
    ALPHA,
    B_BOOT,
    B_OUTER,
    CI_LEVEL,
    DELTA,
    FIXED_COVERAGE,
    FWER,
    H3_FALLBACK_ALPHAS,
    H3_VALID,
    H4_DEGENERATE,
    H6_SECONDARY_SOURCE,
    H6B_CELLS,
    H7_AUROC_LB,
    PLAN_SEED,
    R_INNER,
    R_SPLITS,
    SMALL_CELL_MULT,
    START_MULT,
    TAU,
    UCB_BONFERRONI,
    UNANIMOUS_MIN_DICE,
)
from .signals import H4_COMPARATORS, PRIMARY_SIGNAL
from .stats import Resample, auroc, bootstrap_pvalue, holm, nanmean, one_sided_bounds, percentile_ci

__all__ = [
    "h4",
    "h4_decision_label",
    "h5",
    "min_abstention",
    "small_cells",
    "small_cell_pool",
    "h6_loco",
    "h6_secondary",
    "h6b_study",
    "h6b",
    "h6c",
    "h7",
    "unanimously_wrong",
]


def _index(seq: Sequence[Any], x: Any) -> int | None:
    lst = list(seq)
    return lst.index(x) if x in lst else None


# ------------------------------------------------------------------------------------------ H4


def h4_decision_label(rejected: bool, ci_low: float, ci_high: float) -> str:
    """Sec. 11.2: ``"superior"`` if the Holm-adjusted test rejects; ``"no_better"`` if the 95% CI of
    the difference includes 0; ``"worse"`` if it lies entirely below 0. A CI entirely above 0
    without a Holm rejection is ``"positive_not_significant"`` (a case the plan leaves open)."""
    if rejected:
        return "superior"
    if not (np.isfinite(ci_low) and np.isfinite(ci_high)):
        return "not_available"
    if ci_low <= 0.0 <= ci_high:
        return "no_better"
    if ci_high < 0.0:
        return "worse"
    return "positive_not_significant"


def h4(arr: PooledArrays, boot: Mapping[str, NDArray[np.float64]], boot_signals: Sequence[str],
       boot_alphas: Sequence[float], *, alpha: float = ALPHA, primary: str = PRIMARY_SIGNAL,
       comparators: Sequence[str] = H4_COMPARATORS, level: float = FWER) -> tuple[pd.DataFrame, dict[str, Any]]:
    """H4 (Sec. 11.2) from the primary study ``arr`` and its nested bootstrap ``boot``.

    Statistic: ``Delta = C-bar(S_agree) - C-bar(comparator)`` at the primary (paired over the same
    splits). Degenerate case (every family signal has C-bar < 0.02; an unavailable signal counts as
    0): ``Delta = U_{0.20}(comparator) - U_{0.20}(S_agree)`` (lower U is better). One-sided
    bootstrap p-values, Holm over the 4 comparisons at FWER 0.05; an unavailable comparator keeps
    its place in the family with p = 1.
    """
    st = pooled_statistics(arr)
    ai = arr.alphas.index(float(alpha))
    bai = list(boot_alphas).index(float(alpha))
    c20 = _index(arr.levels, FIXED_COVERAGE)
    cbar = {s: float(st["cbar"][arr.signals.index(s), ai]) if s in arr.signals else 0.0
            for s in (primary, *comparators)}
    degenerate = all(v < H4_DEGENERATE for v in cbar.values())
    rows = []
    for comp in comparators:
        row: dict[str, Any] = {"comparator": comp, "statistic": "U_0.20 difference" if degenerate else "C_bar difference"}
        if comp not in arr.signals or primary not in arr.signals or comp not in boot_signals:
            row.update(estimate=np.nan, p_value=1.0, ci_low=np.nan, ci_high=np.nan, available=False)
            rows.append(row)
            continue
        i0, i1 = arr.signals.index(primary), arr.signals.index(comp)
        b0, b1 = list(boot_signals).index(primary), list(boot_signals).index(comp)
        if degenerate:
            est = float(st["ucb_mean"][i1, c20] - st["ucb_mean"][i0, c20])
            reps = boot["ucb_mean"][:, b1, c20] - boot["ucb_mean"][:, b0, c20]
        else:
            est = float(st["cbar"][i0, ai] - st["cbar"][i1, ai])
            reps = boot["cbar"][:, b0, bai] - boot["cbar"][:, b1, bai]
        lo, hi = percentile_ci(reps, CI_LEVEL)
        row.update(estimate=est, p_value=bootstrap_pvalue(reps), ci_low=float(lo), ci_high=float(hi), available=True,
                   B=int(reps.size))
        rows.append(row)
    tab = pd.DataFrame(rows)
    hr = holm(tab["p_value"].to_numpy(dtype=float), level)
    tab["p_holm"] = hr.adjusted
    tab["reject"] = hr.reject
    tab["decision"] = [h4_decision_label(bool(r), lo, hi) if av else "not_available"
                       for r, lo, hi, av in zip(tab["reject"], tab["ci_low"], tab["ci_high"], tab["available"])]
    tab.insert(0, "primary", primary)
    pace = tab[tab["comparator"] == "S_pace"]
    comparisons = {r["comparator"]: r["decision"] for _, r in tab.iterrows()}
    decision = {
        "decision": comparisons, "degenerate_case": degenerate, "cbar": cbar, "alpha": float(alpha),
        "comparisons": comparisons,
        "single_pass_matches_k8": bool(len(pace) and pace["decision"].iloc[0] in ("no_better", "worse")),
        "holm_level": level,
    }
    return tab, decision


# ------------------------------------------------------------------------------------------ H5


def min_abstention(base_error: float, alpha: float) -> float:
    """Minimum abstention any distribution-free method needs in a cell with base error ``mu``:
    ``max(0, (mu - alpha) / (1 - alpha))`` (Sec. 11.3, 14.3 W4)."""
    if not np.isfinite(base_error):
        return float("nan")
    return max(0.0, (float(base_error) - float(alpha)) / (1.0 - float(alpha)))


def _cell_base_error(pop: Population, tau: float = TAU) -> dict[str, tuple[float, float]]:
    """Per cell (and ``ALL``): ``(volume-weighted, item-weighted)`` rate of ``Dice < tau``."""
    err = (pop.dice < tau).astype(float)
    out = {}
    for cell in [*pop.cells, ALL]:
        m = np.ones(err.size, dtype=bool) if cell == ALL else pop.groups == cell
        if not m.any():
            out[cell] = (np.nan, np.nan)
            continue
        w = cluster_weights(pop.clusters[m])
        out[cell] = (float((w * err[m]).sum() / w.sum()), float(err[m].mean()))
    return out


def h5(pop: Population, arr: PooledArrays, boot: Mapping[str, NDArray[np.float64]], boot_signals: Sequence[str],
       boot_alphas: Sequence[float], op: Mapping[str, Any], *, signal: str = PRIMARY_SIGNAL,
       delta: float = DELTA, level: float = FWER) -> tuple[pd.DataFrame, dict[str, Any]]:
    """H5 (Sec. 11.3): does pooled calibration hide per-modality violations?

    Per cell ``g``: ``E_g`` (module docstring) on the original data (R splits) and its nested
    bootstrap replicates; one-sided test of ``E_g > 0``; Holm over the cells. "Supported" if any
    cell rejects. For a rejecting cell the repair is confirmed if Mondrian's own violation frequency
    is <= 0.180. Also per cell: pooled vs Mondrian coverage, P_fire, the observed base error and the
    feasibility minimum abstention, and whether the cell is uncertifiable (Sec. 12).
    """
    st = pooled_statistics(arr)
    si, bsi = arr.signals.index(signal), list(boot_signals).index(signal)
    fixed = op["kind"] != "ltt"
    a_op = float(op["alpha"]) if not fixed else ALPHA
    ai = arr.alphas.index(a_op)
    bai = None if fixed else list(boot_alphas).index(a_op)
    base = _cell_base_error(pop)
    feas = certifiability_table(pop.groups, pop.clusters, a_op, delta, mode="one_per_cluster", start_mult=START_MULT)
    feas = feas[feas["scheme"] == "mondrian"].set_index("group")
    mon = arr.mondrian
    rows = []
    for cell in _cell_order(pop.cells):
        k = arr.cells.index(cell)
        if fixed:
            est, reps = float(st["E_fixed"][si, k]), boot["E_fixed"][:, bsi, k]
        else:
            est, reps = float(st["E"][si, ai, k]), boot["E"][:, bsi, bai, k]
        lo, hi = percentile_ci(reps, CI_LEVEL)
        row: dict[str, Any] = {
            "cell": cell, "operating_point": "fixed_coverage_0.20" if fixed else f"alpha={a_op:g}",
            "E": est, "E_ci_low": float(lo), "E_ci_high": float(hi), "p_value": bootstrap_pvalue(reps),
            "pooled_risk_answered": float(st["E"][si, ai, k] + a_op), "pooled_coverage_cw": float(st["cov_cw_mean"][si, ai, k]),
            "n_answered_splits": int(st["n_answered"][si, ai, k]),
            "base_error_cw": base[cell][0], "base_error_items": base[cell][1],
            "min_abstention": min_abstention(base[cell][0], a_op),
        }
        if mon is not None:
            rc = mon["risk_cw"][:, si, ai, k]
            row["mondrian_coverage_cw"] = float(np.nan_to_num(mon["cov_cw"][:, si, ai, k], nan=0.0).mean())
            row["mondrian_P_fire"] = float(mon["certified"][:, si, ai, k].mean())
            row["mondrian_violation_freq"] = float(np.where(np.isnan(rc), False, rc > a_op).mean())
            row["mondrian_E"] = nanmean(rc) - a_op
        if cell in feas.index:
            f = feas.loc[cell]
            row.update(n_cal_units=int(f["n_cal_units"]), needs_answered=float(f["n_start"]),
                       uncertifiable=not bool(f["certifiable"]), certifiability_reason=str(f["reason"]))
        rows.append(row)
    tab = pd.DataFrame(rows)
    hr = holm(tab["p_value"].to_numpy(dtype=float), level)
    tab["p_holm"], tab["reject"] = hr.adjusted, hr.reject
    if "mondrian_violation_freq" in tab:
        tab["repair_confirmed"] = [bool(r and v <= H3_VALID) if r else None
                                   for r, v in zip(tab["reject"], tab["mondrian_violation_freq"])]
    dec = {"operating_point": dict(op), "signal": signal,
           "decision": "supported" if bool(tab["reject"].any()) else "not_supported",
           "rejecting_cells": tab.loc[tab["reject"], "cell"].tolist(), "holm_level": level,
           "repair_confirmed": {r["cell"]: r.get("repair_confirmed") for _, r in tab.iterrows() if r["reject"]}}
    return tab, dec


# ------------------------------------------------------------------- Sec. 12 small-cell pool


def small_cells(groups: NDArray[Any], clusters: NDArray[Any], *, alpha: float = ALPHA, delta: float = DELTA,
                mult: float = SMALL_CELL_MULT) -> dict[str, int]:
    """Cells that cannot certify even 50% coverage (Sec. 12): ``n_cal = floor(G_c / 2) <
    mult * m0(alpha, delta)`` (``mult = 3``: 33 at the primary). Returns ``{cell: n_cal}`` in
    :data:`rgcal.groups.GROUP6` order."""
    need = float(mult) * min_calibration_n(float(alpha), float(delta))
    df = pd.DataFrame({"g": np.asarray(groups, dtype=object), "c": np.asarray(clusters)})
    n_cal = (df.groupby("g")["c"].nunique() // 2).to_dict()
    return {str(c): int(n_cal[c]) for c in _cell_order(list(n_cal)) if n_cal[c] < need - 1e-9}


def small_cell_pool(pop: Population, *, signal: str = PRIMARY_SIGNAL,
                    alphas: Sequence[float] = (ALPHA, *H3_FALLBACK_ALPHAS), delta: float = DELTA,
                    R: int = R_SPLITS, seed: int = PLAN_SEED, membership_alpha: float = ALPHA,
                    tau: float = TAU) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Hierarchical fallback of Sec. 12 (secondary): the cells of :func:`small_cells` (membership
    fixed at ``membership_alpha``, the primary) merged into one "small-cell pool" and certified
    together; the guarantee holds for the pool, not for each member cell.

    Uses the primary splits and calibration units (:func:`analysis.engine.pooled_study`'s draws:
    ``split_rng(seed, r)``, stratified ``floor`` split, one item per calibration volume) restricted
    to the pool cells, so the pool's ``n_cal`` is the sum of its members' ``floor(G_c / 2)`` (32 for
    PATH + US on ``clean_MedReasoner``). Per split: the pool's own grid from its deployment half
    (volume-weighted, Sec. 10.3), ``j0`` from the pool's ``n_cal``, the plan's certificate, and the
    realised volume-weighted coverage and selective risk on the pool's deployment half.

    Returns ``(table, record)``. ``table`` has, per alpha, a ``"POOL"`` row (C-bar, f+, mean
    realised risk over answering splits, violation frequency, start coverage; ``scope =
    "pool guarantee"``) and one row per member cell with its realised coverage and risk at the
    pool threshold (``scope = "member cell, no per-cell guarantee"``). Empty when no cell is small.
    """
    members = small_cells(pop.groups, pop.clusters, alpha=membership_alpha, delta=delta)
    rec: dict[str, Any] = {"members": members, "n_cal": int(sum(members.values())), "signal": signal,
                           "membership_alpha": float(membership_alpha), "delta": float(delta), "R": int(R),
                           "threshold_n_cal": float(SMALL_CELL_MULT * min_calibration_n(membership_alpha, delta))}
    if not members or signal not in pop.conf:
        return pd.DataFrame(), rec
    s = pop.conf[signal]
    e = (pop.dice < float(tau)).astype(np.float64)
    cl, g = pop.clusters, pop.groups
    in_pool = np.isin(g.astype(str), list(members))
    names = ["POOL", *members]
    al = [float(a) for a in alphas]
    levels = _as_coverages(None)
    shape = (int(R), len(al), len(names))
    cov, risk = np.full(shape, np.nan), np.full(shape, np.nan)
    cert = np.zeros((int(R), len(al)), dtype=bool)
    start = np.full((int(R), len(al)), np.nan)
    n_units = np.zeros(int(R), dtype=np.int64)
    for r in range(int(R)):
        rng = split_rng(seed, r)
        cal, test = cluster_split(cl, 0.5, rng, stratify=g, rounding="floor")
        units = cal[one_per_cluster(cl[cal], rng)]
        units = units[in_pool[units]]
        dep = test[in_pool[test]]
        n_units[r] = units.size
        if dep.size == 0:
            continue
        w = cluster_weights(cl[dep])
        lam_full = coverage_grid(s[dep], levels, w)
        cell_masks = [np.ones(dep.size, dtype=bool)] + [g[dep].astype(str) == c for c in members]
        for ai, a in enumerate(al):
            j0 = start_index(int(units.size), a, delta, mult=START_MULT, coverages=levels)
            start[r, ai] = np.nan if j0 is None else float(levels[j0])
            thr, ok, _ = certify_on_grid(s[units], e[units], a, delta, _truncate(lam_full, j0))
            cert[r, ai] = ok
            acc = s[dep] >= thr if np.isfinite(thr) else np.zeros(dep.size, dtype=bool)
            for k, m in enumerate(cell_masks):
                if not m.any():
                    continue
                wk = cluster_weights(cl[dep][m])
                wa = float(wk[acc[m]].sum())
                cov[r, ai, k] = wa / float(wk.sum())
                risk[r, ai, k] = float((wk * e[dep][m])[acc[m]].sum() / wa) if wa > 0 else np.nan
    rows = []
    for ai, a in enumerate(al):
        for k, name in enumerate(names):
            rc = risk[:, ai, k]
            row: dict[str, Any] = {
                "alpha": a, "group": name, "members": "+".join(members) if k == 0 else name,
                "scope": "pool guarantee" if k == 0 else "member cell, no per-cell guarantee",
                "C_bar": float(np.nan_to_num(cov[:, ai, k], nan=0.0).mean()),
                "risk_answered_mean": nanmean(rc), "n_answered_splits": int(np.isfinite(rc).sum()),
                "violation_freq": float(np.where(np.isnan(rc), False, rc > a).mean()),
            }
            if k == 0:
                row.update(f_plus=float(cert[:, ai].mean()), n_cal_units=float(n_units.mean()),
                           start_coverage=nanmean(start[:, ai]))
            rows.append(row)
    tab = pd.DataFrame(rows)
    pool = tab[(tab["group"] == "POOL")].set_index("alpha")
    rec["pool"] = {f"alpha={a:g}": {"C_bar": float(pool.at[a, "C_bar"]), "f_plus": float(pool.at[a, "f_plus"]),
                                    "violation_freq": float(pool.at[a, "violation_freq"])} for a in al}
    return tab, rec


# ------------------------------------------------------------------------------------------ H6


def _shift_replicate(rs: Resample, conf: Mapping[str, NDArray[np.float64]], dice: NDArray[np.float64],
                     groups: NDArray[np.object_], roles: NDArray[np.object_], source: Any, target: Any,
                     alphas: tuple[float, ...], delta: float, R_inner: int, seed: int, within: bool,
                     fixed_coverage: float | None) -> dict[str, NDArray[np.float64]]:
    arr = shift_study({k: v[rs.idx] for k, v in conf.items()}, dice[rs.idx], rs.copy, groups[rs.idx], roles[rs.idx],
                      source=source, target=target, alphas=alphas, delta=delta, R=R_inner, seed=seed, within=within,
                      fixed_coverage=fixed_coverage, split_on=rs.orig)
    st = shift_statistics(arr)
    return {"E": st["E"][..., -1], "E_fixed": st["E_fixed"][..., -1], "cbar": st["cbar"][..., -1]}


def _op_args(op: Mapping[str, Any]) -> tuple[tuple[float, ...], float | None]:
    if op["kind"] == "ltt":
        return (float(op["alpha"]),), None
    return (ALPHA,), FIXED_COVERAGE


def _excess(st: Mapping[str, NDArray[np.float64]], op: Mapping[str, Any], arm: int = 0) -> float:
    """``E`` of the ``"ALL"`` target row of arm ``arm`` (first signal, first alpha)."""
    if op["kind"] == "ltt":
        return float(st["E"][arm, 0, 0, -1])
    return float(st["E_fixed"][arm, 0, -1])


def _boot_excess(boot: Mapping[str, NDArray[np.float64]], op: Mapping[str, Any], arm: int = 0) -> NDArray[np.float64]:
    if op["kind"] == "ltt":
        return boot["E"][:, arm, 0, 0]
    return boot["E_fixed"][:, arm, 0]


def h6_loco(pop: Population, op: Mapping[str, Any], *, arr: PooledArrays | None = None, signal: str = PRIMARY_SIGNAL,
            delta: float = DELTA, R: int = R_SPLITS, B: int = B_OUTER, R_inner: int = R_INNER, seed: int = PLAN_SEED,
            level: float = FWER, progress: Callable[[str], None] | None = None, workers: int = 1
            ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """H6 leave-one-cell-out (Sec. 11.4). For each cell ``g``: calibrate on one item per volume of
    a random 50% of the other cells' volumes and deploy on the deployment half of ``g``
    (:func:`analysis.engine.shift_study` with ``within=False``, the exact design of
    ``docs/amendments_pending/rgcal.md`` D). ``E_g^LOCO`` as in H5; nested bootstrap; Holm over the
    cells. Also ``E_g^LOCO - E_g^Mondrian`` (from ``arr``'s Mondrian study, LTT operating point
    only) and the KS score-shift diagnostic (cell vs rest)."""
    conf = {signal: pop.conf[signal]}
    alphas, fc = _op_args(op)
    st_m = pooled_statistics(arr) if arr is not None else None
    rows = []
    for cell in _cell_order(pop.cells):
        roles = np.where(pop.groups == cell, "target", "source").astype(object)
        sh = shift_study(conf, pop.dice, pop.clusters, pop.groups, roles, alphas=alphas, delta=delta, R=R, seed=seed,
                         within=False, fixed_coverage=fc)
        st = shift_statistics(sh)
        stat = partial(_shift_replicate, conf=conf, dice=pop.dice, groups=pop.groups, roles=roles, source="source",
                       target="target", alphas=alphas, delta=float(delta), R_inner=int(R_inner), seed=int(seed),
                       within=False, fixed_coverage=fc)
        boot = nested_bootstrap(stat, pop.clusters, B=B, seed=seed, workers=workers)
        reps = _boot_excess(boot, op)
        lo, hi = percentile_ci(reps, CI_LEVEL)
        e = _excess(st, op)
        ks = score_shift_ks(pop.conf[signal], roles, source="source", target="target")
        row: dict[str, Any] = {"cell": cell, "E_loco": e, "E_ci_low": float(lo), "E_ci_high": float(hi),
                               "p_value": bootstrap_pvalue(reps), "coverage_cw_mean": float(st["cbar"][0, 0, 0, -1]),
                               "certified_frac": float(st["fplus"][0, 0, 0]),
                               "n_answered_splits": int(st["n_answered"][0, 0, 0, -1]),
                               "ks_statistic": ks["ks_statistic"], "ks_pvalue": ks["ks_pvalue"]}
        if st_m is not None and arr is not None and arr.mondrian is not None and op["kind"] == "ltt":
            mon = arr.mondrian
            k, si, ai = arr.cells.index(cell), arr.signals.index(signal), arr.alphas.index(float(op["alpha"]))
            rc = mon["risk_cw"][:, si, ai, k]
            e_m = nanmean(rc) - float(op["alpha"])
            row["E_mondrian"], row["E_loco_minus_mondrian"] = e_m, e - e_m
        rows.append(row)
        if progress is not None:
            progress(f"H6 LOCO {cell} done")
    tab = pd.DataFrame(rows)
    hr = holm(tab["p_value"].to_numpy(dtype=float), level)
    tab["p_holm"], tab["reject"] = hr.adjusted, hr.reject
    dec = {"operating_point": dict(op), "signal": signal,
           "decision": "supported" if bool(tab["reject"].any()) else "not_supported",
           "rejecting_cells": tab.loc[tab["reject"], "cell"].tolist(), "holm_level": level}
    return tab, dec


def h6_secondary(pop: Population, op: Mapping[str, Any], *, signal: str = PRIMARY_SIGNAL,
                 source_cells: Sequence[str] = H6_SECONDARY_SOURCE, delta: float = DELTA, R: int = R_SPLITS,
                 seed: int = PLAN_SEED) -> pd.DataFrame:
    """H6 secondary (Sec. 11.4): calibrate on CT + MRI, deploy on the deployment half of every other
    cell (descriptive; per target cell and ``ALL``)."""
    roles = np.where(np.isin(pop.groups, list(source_cells)), "source", "target").astype(object)
    if not (roles == "target").any() or not (roles == "source").any():
        return pd.DataFrame()
    alphas, fc = _op_args(op)
    sh = shift_study({signal: pop.conf[signal]}, pop.dice, pop.clusters, pop.groups, roles, alphas=alphas, delta=delta,
                     R=R, seed=seed, within=False, fixed_coverage=fc)
    st = shift_statistics(sh)
    rows = []
    for k, grp in enumerate(sh.groups):
        e = float(st["E"][0, 0, 0, k]) if op["kind"] == "ltt" else float(st["E_fixed"][0, 0, k])
        rows.append({"source": "+".join(source_cells), "group": grp, "E": e,
                     "coverage_cw_mean": float(st["cbar"][0, 0, 0, k]), "n_answered_splits": int(st["n_answered"][0, 0, 0, k]),
                     "operating_point": "fixed_coverage_0.20" if fc else f"alpha={alphas[0]:g}"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ H6b


def h6b_study(conf: NDArray[np.float64], dice: NDArray[np.float64], clusters: NDArray[Any], leaked: NDArray[np.bool_],
              *, coverage: float = FIXED_COVERAGE, alpha: float | None = ALPHA, delta: float = DELTA,
              R: int = R_SPLITS, seed: int = PLAN_SEED, split_on: NDArray[Any] | None = None,
              tau: float = TAU) -> dict[str, NDArray[np.float64]]:
    """Per-split arrays of H6b (Sec. 11.4) on the CT + MRI items of ``full``.

    Per split ``r`` (``default_rng(seed + r)``; draw order: a permutation of the clean volumes, a
    permutation of the leaked volumes, then one item per volume in the clean arm and in the leaked
    arm): ``n_arm = floor(#leaked volumes / 2)`` (105) clean volumes form the clean calibration arm,
    the remaining clean volumes (174) the deployment set, and ``n_arm`` leaked volumes the leaked
    arm. At the fixed coverage 0.20 (``lambda_c`` from the deployment set's label-free,
    volume-weighted scores) each arm's calibration error rate ``r_hat`` among its answered units,
    its ``U_{0.20}`` (``1 - delta / 10``), and the realised deployment risk at ``lambda_c``. With
    ``alpha``, also each arm's LTT certificate (Sec. 10.3) on the deployment set's grid and its
    realised coverage. Volumes are drawn without stratification (the plan fixes counts only).
    """
    s, d = np.asarray(conf, dtype=np.float64), np.asarray(dice, dtype=np.float64)
    e = (d < float(tau)).astype(np.float64)
    cl = np.asarray(clusters).reshape(-1)
    lk = np.asarray(leaked, dtype=bool).reshape(-1)
    labels = _split_labels(cl, split_on)
    lab_codes, lab_uniq = encode(labels)
    lab_leaked = np.zeros(lab_uniq.size, dtype=bool)
    lab_leaked[lab_codes[lk]] = True
    if (lab_leaked[lab_codes] != lk).any():
        raise ValueError("leakage must be constant within a volume (split unit)")
    clean_lab = np.flatnonzero(~lab_leaked)
    leak_lab = np.flatnonzero(lab_leaked)
    n_arm = leak_lab.size // 2
    levels = _as_coverages(None)
    udelta = float(delta) / UCB_BONFERRONI
    keys = ("r_clean", "r_leak", "n_clean", "n_leak", "U_clean", "U_leak", "deploy_risk", "deploy_coverage",
            "ltt_cov_clean", "ltt_cov_leak", "ltt_cert_clean", "ltt_cert_leak")
    out = {k: np.full(int(R), np.nan) for k in keys}
    for r in range(int(R)):
        rng = split_rng(seed, r)
        pc = rng.permutation(clean_lab)
        pl = rng.permutation(leak_lab)
        cal_c = np.flatnonzero(np.isin(lab_codes, pc[:n_arm]))
        dep = np.flatnonzero(np.isin(lab_codes, pc[n_arm:]))
        cal_l = np.flatnonzero(np.isin(lab_codes, pl[:n_arm]))
        u_c = cal_c[one_per_cluster(cl[cal_c], rng)]
        u_l = cal_l[one_per_cluster(cl[cal_l], rng)]
        if dep.size == 0:
            continue
        w = cluster_weights(cl[dep])
        lam = float(coverage_grid(s[dep], [float(coverage)], w)[0])
        acc_d = s[dep] >= lam if np.isfinite(lam) else np.zeros(dep.size, dtype=bool)
        wa = float(w[acc_d].sum())
        out["deploy_coverage"][r] = wa / float(w.sum())
        out["deploy_risk"][r] = float((w * e[dep])[acc_d].sum() / wa) if wa > 0 else np.nan
        for tag, units in (("clean", u_c), ("leak", u_l)):
            acc = s[units] >= lam if np.isfinite(lam) else np.zeros(units.size, dtype=bool)
            n, k = int(acc.sum()), float(e[units][acc].sum())
            out[f"n_{tag}"][r] = n
            out[f"r_{tag}"][r] = k / n if n else np.nan
            out[f"U_{tag}"][r] = float(clopper_pearson_upper(k, n, udelta))
            if alpha is not None:
                grid, _ = deployment_grid(s[dep], int(units.size), float(alpha), delta, weights=w, mult=START_MULT,
                                          coverages=levels)
                cert = ltt_certify(s[units], e[units], float(alpha), delta, grid=grid, start="top", min_accept=1)
                thr = cert.threshold
                acc_t = s[dep] >= thr if thr is not None else np.zeros(dep.size, dtype=bool)
                out[f"ltt_cov_{tag}"][r] = float(w[acc_t].sum()) / float(w.sum())
                out[f"ltt_cert_{tag}"][r] = float(cert.certified)
    return out


def _h6b_stats(a: Mapping[str, NDArray[np.float64]]) -> dict[str, float]:
    diff = a["r_clean"] - a["r_leak"]
    ok = np.isfinite(diff)
    with np.errstate(invalid="ignore"):
        ex_c = np.where(np.isfinite(a["deploy_risk"]), a["deploy_risk"] > a["U_clean"], False)
        ex_l = np.where(np.isfinite(a["deploy_risk"]), a["deploy_risk"] > a["U_leak"], False)
    return {"Delta": float(diff[ok].mean()) if ok.any() else float("nan"), "n_splits_defined": float(ok.sum()),
            "r_clean_mean": nanmean(a["r_clean"]),
            "r_leak_mean": nanmean(a["r_leak"]),
            "exceed_U_clean": float(ex_c.mean()), "exceed_U_leak": float(ex_l.mean()),
            "deploy_risk_mean": nanmean(a["deploy_risk"]),
            "ltt_coverage_clean": nanmean(a["ltt_cov_clean"]),
            "ltt_coverage_leak": nanmean(a["ltt_cov_leak"])}


def _h6b_replicate(rs: Resample, conf: NDArray[np.float64], dice: NDArray[np.float64], leaked: NDArray[np.bool_],
                   alpha: float | None, delta: float, R_inner: int, seed: int) -> dict[str, float]:
    a = h6b_study(conf[rs.idx], dice[rs.idx], rs.copy, leaked[rs.idx], alpha=alpha, delta=delta, R=R_inner, seed=seed,
                  split_on=rs.orig)
    return {"Delta": _h6b_stats(a)["Delta"]}


def h6b(table: pd.DataFrame, op: Mapping[str, Any], *, signal: str = PRIMARY_SIGNAL, cells: Sequence[str] = H6B_CELLS,
        leak_flag: str = "clean_MedReasoner", delta: float = DELTA, R: int = R_SPLITS, B: int = B_OUTER,
        R_inner: int = R_INNER, seed: int = PLAN_SEED, workers: int = 1
        ) -> tuple[dict[str, Any], dict[str, NDArray[np.float64]]]:
    """H6b (Sec. 11.4) on the per-item table of the primary run (all items, rule V).

    Population: CT and MRI items; leaked = not ``clean_MedReasoner`` (rule V: 210 leaked and 279
    clean volume groups). ``Delta = mean over splits of (r_clean - r_leak)``; "supported" if the
    one-sided 95% nested-bootstrap lower bound of Delta is > 0, "refuted" if the upper bound is < 0,
    else "inconclusive". Returns the decision record and the per-split arrays.
    """
    t = table[table["group"].isin(list(cells))].reset_index(drop=True)
    conf = confidence(t, signal)
    dice = t["dice"].to_numpy(dtype=float)
    leaked = ~t[leak_flag].astype(bool).to_numpy()
    cl = t["cluster"].to_numpy()
    alpha = float(op["alpha"]) if op.get("kind") == "ltt" else None
    arrs = h6b_study(conf, dice, cl, leaked, alpha=alpha, delta=delta, R=R, seed=seed)
    st = _h6b_stats(arrs)
    stat = partial(_h6b_replicate, conf=conf, dice=dice, leaked=leaked, alpha=alpha, delta=float(delta),
                   R_inner=int(R_inner), seed=int(seed))
    boot = nested_bootstrap(stat, cl, B=B, seed=seed, workers=workers)
    lo, hi = one_sided_bounds(boot["Delta"], 0.95)
    lo, hi = float(lo), float(hi)
    decision = "supported" if lo > 0 else ("refuted" if hi < 0 else "inconclusive")
    leak_groups = int(encode(cl[leaked])[1].size)
    clean_groups = int(encode(cl[~leaked])[1].size)
    rec = {**st, "lower_95_one_sided": lo, "upper_95_one_sided": hi, "decision": decision, "signal": signal,
           "cells": list(cells), "leaked_groups": leak_groups, "clean_groups": clean_groups,
           "arm_volumes": leak_groups // 2, "deployment_volumes": clean_groups - leak_groups // 2,
           "coverage": FIXED_COVERAGE, "operating_point": dict(op), "B": int(B), "R": int(R)}
    return rec, arrs


# ------------------------------------------------------------------------------------------ H6c


def _h6c_frame(table: pd.DataFrame, subset: str | None, signal: str, *, mri_only: bool = False
               ) -> tuple[pd.DataFrame, NDArray[np.float64], int]:
    """Rows of ``table`` in the H6c population of ``subset`` (shared groups dropped) with the half
    in ``_half``, the confidence of ``signal`` and the number of dropped shared groups."""
    pop = h6c_population(None, subset=subset)
    d = table.merge(pop[["item_id", "umrg6k_half"]].rename(columns={"umrg6k_half": "_half"}), on="item_id", how="inner")
    if mri_only:
        d = d[d["group"] == "MRI"].reset_index(drop=True)
    if not (d["cluster"].astype(str) == d["volume_group"].astype(str)).all():
        raise ValueError("the table's clusters are not the rule-V volume groups")
    return d, confidence(d, signal), int(pop.attrs.get("n_shared_groups_dropped", 0))


def h6c(table: pd.DataFrame, *, signal: str = PRIMARY_SIGNAL, delta: float = DELTA, R: int = R_SPLITS,
        B: int = B_OUTER, R_inner: int = R_INNER, seed: int = PLAN_SEED, level: float = FWER,
        companions: bool = True, workers: int = 1) -> tuple[dict[str, Any], pd.DataFrame]:
    """H6c (Sec. 11.4): calibrate on the U-MRG-6K half, deploy on the complement (``clean_MedReasoner``,
    rule V, 35 shared groups dropped; :func:`rgcal.shift.h6c_population`).

    Operating point: the smallest alpha in {0.20, 0.25, 0.30} at which the shift arm's mean
    coverage on the target-deployment half is >= 0.05, else the fixed coverage 0.20 with the
    realised target risk compared with the shift arm's ``U_{0.20}`` (``docs/amendments_pending/
    rgcal.md`` B1, reading (a)). Single one-sided nested-bootstrap test of ``E^shift > 0`` at 0.05.
    Also ``E^shift - E^within`` with its CI and the KS diagnostic; companions (descriptive):
    the reverse direction, MRI only, ``clean_shared_strict`` and ``full`` (leaky).
    """
    d, conf, n_shared = _h6c_frame(table, "clean_MedReasoner", signal)
    roles = d["_half"].to_numpy(dtype=object)
    groups = d["group"].to_numpy(dtype=object)
    dice = d["dice"].to_numpy(dtype=float)
    cl = d["cluster"].to_numpy()
    alphas = (ALPHA, *H3_FALLBACK_ALPHAS)
    sh = shift_study({signal: conf}, dice, cl, groups, roles, source="6K", target="complement", alphas=alphas,
                     delta=delta, R=R, seed=seed, within=True, fixed_coverage=FIXED_COVERAGE)
    st = shift_statistics(sh)
    cbar_shift = {a: float(st["cbar"][0, 0, i, -1]) for i, a in enumerate(alphas)}
    op = operating_point(cbar_shift)
    ai = alphas.index(float(op["alpha"])) if op["kind"] == "ltt" else 0
    if op["kind"] == "ltt":
        e_shift, e_within = float(st["E"][0, 0, ai, -1]), float(st["E"][1, 0, ai, -1])
    else:
        e_shift, e_within = float(st["E_fixed"][0, 0, -1]), float(st["E_fixed"][1, 0, -1])
    a_op, fc = _op_args(op)
    stat = partial(_shift_replicate, conf={signal: conf}, dice=dice, groups=groups, roles=roles, source="6K",
                   target="complement", alphas=a_op, delta=float(delta), R_inner=int(R_inner), seed=int(seed),
                   within=True, fixed_coverage=fc)
    boot = nested_bootstrap(stat, cl, B=B, seed=seed, workers=workers)
    rs, rw = _boot_excess(boot, op, 0), _boot_excess(boot, op, 1)
    p = bootstrap_pvalue(rs)
    lo, hi = percentile_ci(rs, CI_LEVEL)
    dlo, dhi = percentile_ci(rs - rw, CI_LEVEL)
    ks = score_shift_ks(conf, roles, source="6K", target="complement")
    rec = {"signal": signal, "operating_point": op, "cbar_shift_by_alpha": cbar_shift, "E_shift": e_shift,
           "E_within": e_within, "E_shift_ci": [float(lo), float(hi)], "p_value": p, "level": level,
           "decision": "supported" if p <= level else "not_supported", "E_shift_minus_within": e_shift - e_within,
           "E_shift_minus_within_ci": [float(dlo), float(dhi)], "ks": ks, "n_shared_groups_dropped": n_shared,
           "n_cal_shift_mean": float(sh.n_units[:, 0].mean()), "n_cal_within_mean": float(sh.n_units[:, 1].mean()),
           "start_coverage_shift": nanmean(sh.start_cov[:, 0, ai]),
           "start_coverage_within": nanmean(sh.start_cov[:, 1, ai]), "B": int(B), "R": int(R)}
    comp_rows = []
    if companions:
        specs = [("reverse (complement -> 6K)", "clean_MedReasoner", False, ("complement", "6K")),
                 ("MRI only", "clean_MedReasoner", True, ("6K", "complement")),
                 ("clean_shared_strict", "clean_shared_strict", False, ("6K", "complement")),
                 ("full (leaky)", "full", False, ("6K", "complement"))]
        for name, subset, mri, (src, tgt) in specs:
            dd, cc, _ = _h6c_frame(table, subset, signal, mri_only=mri)
            r_ = dd["_half"].to_numpy(dtype=object)
            if not ((r_ == src).any() and (r_ == tgt).any()):
                continue
            s2 = shift_study({signal: cc}, dd["dice"].to_numpy(dtype=float), dd["cluster"].to_numpy(),
                             dd["group"].to_numpy(dtype=object), r_, source=src, target=tgt, alphas=a_op, delta=delta,
                             R=R, seed=seed, within=True, fixed_coverage=fc)
            t2 = shift_statistics(s2)
            for mi, arm in enumerate(s2.arms):
                comp_rows.append({"companion": name, "source": src, "target": tgt, "arm": arm,
                                  "E": _excess(t2, op, mi), "coverage_cw_mean": float(t2["cbar"][mi, 0, 0, -1]),
                                  "certified_frac": float(t2["fplus"][mi, 0, 0]),
                                  "n_cal_mean": float(s2.n_units[:, mi].mean()),
                                  "source_items": int((r_ == src).sum()), "target_items": int((r_ == tgt).sum())})
    return rec, pd.DataFrame(comp_rows)


# ------------------------------------------------------------------------------------------ H7


def _h7_stat(ious: NDArray[np.float64], ok: NDArray[np.float64], avail: NDArray[np.float64]) -> NDArray[np.float64]:
    """AUROC per model column (its available items only), then each column minus column 0."""
    aucs = []
    for j in range(ious.shape[1]):
        m = avail[:, j] > 0
        aucs.append(auroc(ious[m, j], ok[m, j] > 0) if m.any() else np.nan)
    a = np.asarray(aucs, dtype=np.float64)
    return np.concatenate([a, a[0] - a])


def h7(tables: Mapping[str, pd.DataFrame], *, primary: str, end_to_end: Sequence[str], references: Sequence[str] = (),
       subset: str = "clean_shared_strict", tau: float = TAU, B: int = B_BOOT, seed: int = PLAN_SEED,
       level: float = FWER, all_items: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """H7 (Sec. 11.5): AUROC of ``seg_pred_iou`` for predicting Dice >= tau on ``clean_shared_strict``.

    ``tables`` maps a model label to its per-item table (``item_id``, ``dice``, ``seg_pred_iou``,
    ``mask_empty``, ``cluster`` and the subset column). By default each model's AUROC uses its own
    items with a finite ``seg_pred_iou`` (the segmenter ran and produced a mask); ``all_items=True``
    (sensitivity) uses every item with a missing IoU at ``-inf``. Volume-cluster bootstrap
    (B = 2,000) on the union of items; paired differences ``AUROC_primary - AUROC_m``; one-sided
    tests, Holm over the end-to-end models. "supported" if the primary's CI lower bound > 0.60 and
    every end-to-end difference rejects; "refuted" if any end-to-end point estimate is >= the
    primary's; else "inconclusive".
    """
    labels = [primary, *[m for m in end_to_end if m in tables], *[m for m in references if m in tables]]
    base = tables[primary]
    base = base[base[subset].astype(bool)][["item_id", "cluster"]]
    ious, oks, avs = [], [], []
    for lab in labels:
        t = tables[lab].set_index("item_id").reindex(base["item_id"])
        iou = pd.to_numeric(t["seg_pred_iou"], errors="coerce").to_numpy(dtype=float) if "seg_pred_iou" in t \
            else np.full(len(base), np.nan)
        dice = t["dice"].to_numpy(dtype=float)
        avail = np.isfinite(iou) & np.isfinite(dice)
        if all_items:
            avail = np.isfinite(dice)
            iou = np.where(np.isfinite(iou), iou, -np.inf)
        ious.append(np.where(np.isfinite(iou) | np.isneginf(iou), iou, -np.inf))
        oks.append((np.nan_to_num(dice, nan=0.0) >= tau).astype(float))
        avs.append(avail.astype(float))
    I, O, A = np.column_stack(ious), np.column_stack(oks), np.column_stack(avs)
    bs = cluster_bootstrap(_h7_stat, base["cluster"].to_numpy(), I, O, A, n_boot=int(B), seed=int(seed))
    K = len(labels)
    rows = []
    for j, lab in enumerate(labels):
        role = "primary" if j == 0 else ("end_to_end" if lab in end_to_end else "reference")
        d_reps = bs.replicates[:, K + j]
        rows.append({"model": lab, "role": role, "n_items": int(A[:, j].sum()),
                     "n_correct": int((A[:, j] * O[:, j]).sum()), "auroc": float(bs.estimate[j]),
                     "ci_low": float(bs.lower[j]), "ci_high": float(bs.upper[j]),
                     "diff_primary_minus_model": float(bs.estimate[K + j]) if j else np.nan,
                     "diff_ci_low": float(bs.lower[K + j]) if j else np.nan,
                     "diff_ci_high": float(bs.upper[K + j]) if j else np.nan,
                     "p_value": bootstrap_pvalue(d_reps) if role == "end_to_end" else np.nan})
    tab = pd.DataFrame(rows)
    e2e = tab["role"] == "end_to_end"
    tab["p_holm"], tab["reject"] = np.nan, False
    if e2e.any():
        hr = holm(tab.loc[e2e, "p_value"].to_numpy(dtype=float), level)
        tab.loc[e2e, "p_holm"] = hr.adjusted
        tab.loc[e2e, "reject"] = hr.reject
    prim = tab.iloc[0]
    if not e2e.any():
        decision = "not_available"
    elif bool((tab.loc[e2e, "auroc"] >= prim["auroc"]).any()):
        decision = "refuted"
    elif prim["ci_low"] > H7_AUROC_LB and bool(tab.loc[e2e, "reject"].all()):
        decision = "supported"
    else:
        decision = "inconclusive"
    return tab, {"decision": decision, "primary": primary, "end_to_end": tab.loc[e2e, "model"].tolist(),
                 "subset": subset, "all_items": all_items, "holm_level": level, "auroc_lower_bound": H7_AUROC_LB}


# ------------------------------------------------------------------------------- unanimously wrong


def unanimously_wrong(pop: Population, *, tau: float = TAU, min_dice: float = UNANIMOUS_MIN_DICE) -> pd.DataFrame:
    """Sec. 11.6, per cell and ``ALL``: the fraction of items whose K sampled masks all agree
    (every chain gave a non-empty mask and the minimum pairwise Dice is >= 0.8) while the greedy
    Dice is < tau. Also the share among errors (the empirical counterpart of the power analysis's
    "confidently wrong" fraction u) and the volume-weighted rate."""
    t = pop.table
    if "ms_min_pairwise_dice" not in t:
        return pd.DataFrame()
    agree = (pd.to_numeric(t["ms_min_pairwise_dice"], errors="coerce").to_numpy(dtype=float) >= min_dice) & \
        (pd.to_numeric(t.get("ms_all_nonempty", 0.0), errors="coerce").fillna(0).to_numpy(dtype=float) > 0)
    wrong = pop.dice < tau
    uw = agree & wrong
    rows = []
    for cell in [*_cell_order(pop.cells), ALL]:
        m = np.ones(uw.size, dtype=bool) if cell == ALL else pop.groups == cell
        if not m.any():
            continue
        w = cluster_weights(pop.clusters[m])
        n_err = int(wrong[m].sum())
        rows.append({"cell": cell, "n_items": int(m.sum()), "n_errors": n_err, "n_agree": int(agree[m].sum()),
                     "n_unanimously_wrong": int(uw[m].sum()), "rate": float(uw[m].mean()),
                     "rate_cw": float((w * uw[m]).sum() / w.sum()),
                     "share_of_errors": float(uw[m].sum() / n_err) if n_err else np.nan,
                     "min_pairwise_dice": min_dice, "tau": tau})
    return pd.DataFrame(rows)

