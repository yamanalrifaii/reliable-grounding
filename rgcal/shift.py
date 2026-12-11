"""Shift studies with the analysis plan's exact design (Sec. 11.4): H6c, and H6 per cell.

:func:`shift_splits` implements the design of H6c (Sec. 11.4), for any
partition of the items into a *source* and a *target* population. Per split
``r`` (``R = 200``; all randomness from ``default_rng(seed + r)``,
:mod:`rgcal.seeds`, in this order):

1. the **target** volume groups are split 50/50, stratified by group6
   (``floor(G_c / 2)`` per cell with ``rounding="floor"``), into a
   target-calibration and a target-deployment half;
2. a random 50% of the **source** volume groups (stratified by group6, same
   rounding) form the source-calibration set;
3. **shift arm**: one item per volume of the source-calibration set;
4. **within-target reference arm**: one item per volume of the
   target-calibration half;
5. both arms are certified with the plan's primary procedure (Sec. 10.3):
   the fixed grid of the **target-deployment half's** label-free,
   volume-weighted score quantiles at ``c_j = j / 100``, started at each
   arm's own ``j0`` (first ``c_j`` with ``c_j * n_cal >= 1.5 m0``), fixed
   sequence with ``start="top"`` and ``min_accept=1``;
6. both thresholds are applied to the **same target-deployment half**, and the
   realised selective risk there (volume-weighted, every deployment volume
   weight 1) is recorded.

The H6c statistic is ``E^shift = mean over splits of (realised risk at the
shift arm's threshold) - alpha``, and ``E^within`` likewise
(:func:`summarize_shift_splits`; splits in which an arm answers nothing
contribute nothing, as in H5). The one-sided nested-bootstrap test of
``E^shift > 0`` (Sec. 13) runs this function on resampled data
(``split_on`` keeps the copies of a volume on one side).

Operating-point fallback (Sec. 11.4, "the H3 fallback"): with
``fixed_coverage=c`` the function also evaluates the rule ``lambda_c`` (the
target-deployment half's label-free threshold at coverage ``c``, as in
Sec. 10.7), which is the same for both arms. Each arm then gets its
one-sided Clopper-Pearson upper bound ``U_c`` on the calibration error rate
among its answered calibration units, at confidence ``1 - ucb_delta``
(default ``delta / 10``, the level of ``U_c`` in Sec. 10.7), and the excess
is ``realised target risk - U_c`` (rows with ``rule="fixed_coverage"``).

H6c itself (:func:`h6c_splits`) uses the U-MRG-6K partition (Sec. 2.6):
source = the "6K" half, target = the "complement", on ``clean_MedReasoner``
(rule V) with the volume groups that have items in both halves dropped
(:func:`h6c_population`: 571 items / 343 groups -> 571 / 223, 35 shared
groups dropped). It is run for MedReasoner only. :func:`h6c_from_table`
runs it on the per-item table of :func:`rgcal.analysis.analyze`.

H6 (leave-one-cell-out) has the same structure without the within-target
arm: for cell ``g``, ``shift_splits(..., roles=np.where(groups == g,
"target", "source"), source="source", target="target", within=False)``
calibrates on one item per volume of a random 50% of the other cells'
volumes and deploys on the deployment half of ``g``.
:func:`rgcal.evaluate.leave_one_group_out` instead deploys on all of ``g``
(descriptive).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from benchmark.items import UMRG6K_SOURCE, UMRG6K_TARGET, apply_rule_v, load_analysis_items, umrg6k_test_ids

from .calibration import per_group_report
from .clusters import Rounding, cluster_split, cluster_weights, encode, one_per_cluster
from .evaluate import _ltt_args, _n_clusters, _prep, _split_labels, _thr
from .ltt import PLAN_START_MULT, _as_coverages, coverage_grid, deployment_grid, ltt_certify
from .pvalues import clopper_pearson_upper
from .seeds import PLAN_SEED, split_rng

__all__ = [
    "H6C_SUBSET",
    "shift_splits",
    "summarize_shift_splits",
    "score_shift_ks",
    "h6c_population",
    "h6c_sizes",
    "h6c_splits",
    "h6c_from_table",
]

#: Population of the confirmatory H6c test (Sec. 11.4): MedReasoner's clean subset under rule V.
H6C_SUBSET: str = "clean_MedReasoner"


def _shared_clusters(clusters: NDArray[Any], roles: NDArray[Any], source: Any, target: Any) -> NDArray[np.bool_]:
    """Items of clusters that have items in both the source and the target role."""
    codes, uniq = encode(clusters)
    in_s = np.bincount(codes, weights=(roles == source).astype(float), minlength=uniq.size) > 0
    in_t = np.bincount(codes, weights=(roles == target).astype(float), minlength=uniq.size) > 0
    return (in_s & in_t)[codes]


def shift_splits(
    scores: ArrayLike,
    losses: ArrayLike,
    clusters: ArrayLike,
    groups: ArrayLike,
    roles: ArrayLike,
    *,
    source: Any = "source",
    target: Any = "target",
    alpha: float,
    delta: float,
    R: int = 200,
    cal_frac: float = 0.5,
    seed: int = PLAN_SEED,
    rounding: Rounding = "floor",
    start_mult: float = PLAN_START_MULT,
    coverages: ArrayLike | None = None,
    within: bool = True,
    fixed_coverage: float | None = None,
    ucb_delta: float | None = None,
    drop_shared: bool = True,
    split_on: ArrayLike | None = None,
    **ltt_kwargs: Any,
) -> pd.DataFrame:
    """Source -> target shift with a target-deployment half (plan Sec. 11.4; module docstring).

    Parameters
    ----------
    scores, losses
        Confidence per item (``-inf`` = forced abstention) and ``1{Dice < tau}``.
    clusters, groups
        Volume group and group6 cell per item; both halves are split
        volume-disjointly, stratified by ``groups``.
    roles, source, target
        Role label per item; items labelled ``source`` form the source
        population, ``target`` the target, any other label is ignored.
    alpha, delta
        Target risk and certificate failure probability (both arms).
    R, cal_frac, seed, rounding
        Splits; split ``r`` uses ``default_rng(seed + r)``. ``rounding="floor"``
        gives ``floor(G_c / 2)`` calibration volumes per cell (the plan).
    start_mult, coverages
        Start ``j0`` and grid levels of Sec. 10.3 (defaults 1.5 and ``j / 100``).
    within
        Also run the within-target reference arm (H6c: yes; H6 per cell: no).
    fixed_coverage, ucb_delta
        Operating-point fallback (module docstring): also evaluate the
        fixed-coverage rule at ``c = fixed_coverage`` with each arm's
        Clopper-Pearson bound at confidence ``1 - ucb_delta`` (default
        ``delta / 10``).
    drop_shared
        Drop volume groups with items in both roles (plan Sec. 2.6; the
        number dropped is in ``n_shared_dropped``). ``False`` raises instead.
    split_on
        Labels the split is drawn on (default ``clusters``; for the nested
        bootstrap, the original volume of each copy; see
        :func:`rgcal.evaluate.evaluate_splits`).
    ltt_kwargs
        ``procedure`` / ``pvalue`` for :func:`rgcal.ltt.ltt_certify`; the start
        is fixed (``start="top"``, ``min_accept=1``).

    Returns
    -------
    One row per split, arm (``"shift"``, ``"within_target"``), rule (``"ltt"``,
    ``"fixed_coverage"``) and target cell (plus ``"ALL"``), all on the
    target-deployment half: ``split, arm, rule, group, threshold, certified,
    reason, start_coverage, n_cal_items, n_cal_volumes, n_cal_used,
    cal_n_accepted, cal_errors, ucb, n_test, n_accepted, coverage, risk,
    violation, n_clusters, coverage_cw, risk_cw, violation_cw, excess_cw``
    and the constants ``source, target, alpha, delta, n_shared_dropped,
    mode, grid``.

    * ``n_cal_items`` / ``n_cal_volumes``: items and volumes of the arm's
      calibration set (source-calibration set, or target-calibration half);
      ``n_cal_used`` = calibration units (one per volume).
    * ``excess_cw``: ``risk_cw - alpha`` for ``"ltt"`` rows, ``risk_cw -
      ucb`` for ``"fixed_coverage"`` rows (NaN when nothing is answered);
      ``violation``/``violation_cw`` compare with the same reference.
    * ``"fixed_coverage"`` rows: ``threshold = lambda_c`` (the same for both
      arms), ``certified`` is NaN and ``reason = "fixed_coverage"``.
    """
    s, loss, cl, g = _prep(scores, losses, clusters, groups)
    assert g is not None
    role = np.asarray(roles, dtype=object).reshape(-1)
    if role.size != s.size:
        raise ValueError("roles must have one label per item")
    if not np.all((loss == 0.0) | (loss == 1.0)):
        raise ValueError("losses must be 0/1 (1{Dice < tau})")
    if fixed_coverage is not None and not (0.0 < float(fixed_coverage) <= 1.0):
        raise ValueError("fixed_coverage must lie in (0, 1]")
    ucb_level = float(delta) / 10.0 if ucb_delta is None else float(ucb_delta)
    lkw = _ltt_args("deployment", ltt_kwargs)
    levels = _as_coverages(coverages)
    labels = _split_labels(cl, split_on)
    shared = _shared_clusters(cl, role, source, target)
    n_shared = _n_clusters(cl[shared])
    if n_shared and not drop_shared:
        raise ValueError(f"{n_shared} volume group(s) have items in both the source and the target")
    S = np.flatnonzero((role == source) & ~shared)
    T = np.flatnonzero((role == target) & ~shared)
    if S.size == 0 or T.size == 0:
        raise ValueError("the source and the target population must both be non-empty")
    tgt_cells = list(pd.unique(pd.Series(g[T])))
    nan = float("nan")
    frames = []
    for r in range(int(R)):
        rng = split_rng(seed, r)
        tc, td = cluster_split(labels[T], cal_frac, rng, stratify=g[T], rounding=rounding)
        t_cal, t_dep = T[tc], T[td]
        sc, _ = cluster_split(labels[S], cal_frac, rng, stratify=g[S], rounding=rounding)
        arms = [("shift", S[sc])] + ([("within_target", t_cal)] if within else [])
        s_dep, l_dep, g_dep, cl_dep = s[t_dep], loss[t_dep], g[t_dep], cl[t_dep]
        w_dep = cluster_weights(cl_dep) if t_dep.size else None
        lam_c = nan
        if fixed_coverage is not None and t_dep.size:
            lam_c = float(coverage_grid(s_dep, [float(fixed_coverage)], w_dep)[0])
        for arm, cal in arms:
            units = cal[one_per_cluster(cl[cal], rng)]
            n_units = int(units.size)
            grid, j0 = deployment_grid(s_dep, n_units, alpha, delta, weights=w_dep, mult=start_mult,
                                       coverages=levels)
            cert = ltt_certify(s[units], loss[units], alpha, delta, grid=grid, **lkw)
            size = {"n_cal_items": int(cal.size), "n_cal_volumes": _n_clusters(cl[cal]), "n_cal_used": n_units}
            rep = per_group_report(cert.accept(s_dep), l_dep, g_dep, alpha, clusters=cl_dep,
                                   all_groups=tgt_cells, thresholds=_thr(cert.threshold))
            rep = rep.assign(arm=arm, rule="ltt", certified=cert.certified, reason=cert.reason,
                             start_coverage=nan if j0 is None else float(levels[j0]), **size,
                             cal_n_accepted=cert.n_accepted, cal_errors=cert.loss_sum, ucb=nan)
            rep["excess_cw"] = rep["risk_cw"] - float(alpha)
            frames.append(rep.assign(split=r))
            if fixed_coverage is not None:
                acc_u = s[units] >= lam_c if np.isfinite(lam_c) else np.zeros(n_units, dtype=bool)
                n_acc, k_err = int(acc_u.sum()), float(loss[units][acc_u].sum())
                ucb = float(clopper_pearson_upper(k_err, n_acc, ucb_level))
                acc = s_dep >= lam_c if np.isfinite(lam_c) else np.zeros(t_dep.size, dtype=bool)
                fx = per_group_report(acc, l_dep, g_dep, ucb, clusters=cl_dep, all_groups=tgt_cells,
                                      thresholds=lam_c)
                fx = fx.assign(arm=arm, rule="fixed_coverage", certified=nan, reason="fixed_coverage",
                               start_coverage=float(fixed_coverage), **size, cal_n_accepted=n_acc,
                               cal_errors=k_err, ucb=ucb)
                fx["excess_cw"] = fx["risk_cw"] - ucb
                frames.append(fx.assign(split=r))
    out = pd.concat(frames, ignore_index=True).rename(columns={"n": "n_test"})
    out["source"] = str(source)
    out["target"] = str(target)
    out["alpha"] = float(alpha)
    out["delta"] = float(delta)
    out["n_shared_dropped"] = n_shared
    out["mode"] = "one_per_cluster"
    out["grid"] = "deployment"
    lead = ["split", "arm", "rule", "group", "threshold", "certified", "reason", "start_coverage", "n_cal_items",
            "n_cal_volumes", "n_cal_used", "cal_n_accepted", "cal_errors", "ucb", "n_test", "n_accepted",
            "coverage", "risk", "violation", "n_clusters", "coverage_cw", "risk_cw", "violation_cw", "excess_cw"]
    return out[[c for c in lead if c in out] + [c for c in out if c not in lead]]


def summarize_shift_splits(df: pd.DataFrame, by: Sequence[str] | None = None) -> pd.DataFrame:
    """Aggregate :func:`shift_splits` rows over splits; adds ``E^shift - E^within``.

    Per ``by`` cell (default: the identity columns present among ``run_id,
    model, signal, source, target, alpha, delta, rule, arm, group``):
    ``R``, ``certified_frac``, ``coverage_cw_mean``, ``risk_cw_mean`` (over
    splits that answered), ``n_answered`` (such splits), ``E`` (mean
    ``excess_cw`` over those splits: ``E^shift`` / ``E^within`` of
    Sec. 11.4), ``violation_freq_cw`` and ``ucb_mean``. For every cell with
    both arms, a row ``arm = "shift_minus_within"`` holds ``E`` = ``E^shift -
    E^within`` (other columns NaN). The difference is built only for key
    combinations present in ``df``, so stacked runs or directions (for
    example the Sec. 11.4 reverse-direction companion next to the forward
    run) never produce rows for pairs that do not exist.
    """
    if by is None:
        by = [c for c in ("run_id", "model", "signal", "source", "target", "alpha", "delta", "rule", "arm", "group")
              if c in df.columns]
    work = df.copy()
    for col in ("certified", "violation_cw"):
        work[col] = pd.to_numeric(work[col], errors="coerce").astype(float)
    out = work.groupby(list(by), sort=False, dropna=False).agg(
        R=("split", "size"),
        certified_frac=("certified", "mean"),
        coverage_cw_mean=("coverage_cw", "mean"),
        risk_cw_mean=("risk_cw", "mean"),
        n_answered=("risk_cw", "count"),
        E=("excess_cw", "mean"),
        violation_freq_cw=("violation_cw", "mean"),
        ucb_mean=("ucb", "mean"),
    ).reset_index()
    if "arm" in by:
        keys = [c for c in by if c != "arm"]
        sh, wi = (out.loc[out["arm"] == arm, keys + ["E"]] for arm in ("shift", "within_target"))
        if keys and len(sh) and len(wi):
            # inner merge on the cells present in both arms (a pivot would reindex on the Cartesian
            # product of the keys); pandas matches NaN keys, as groupby(dropna=False) keeps them
            both = sh.merge(wi, on=keys, how="inner", suffixes=("_shift", "_within"))
            diff = both[keys].assign(E=both["E_shift"] - both["E_within"], arm="shift_minus_within")
            out = pd.concat([out, diff], ignore_index=True)
    return out


def score_shift_ks(scores: ArrayLike, roles: ArrayLike, *, source: Any = "source",
                   target: Any = "target") -> dict[str, float]:
    """Two-sample KS diagnostic of a score shift (plan Sec. 11.4; descriptive).

    Compares the finite scores of the source and target items (item level;
    items of one volume are not independent, so the p-value is descriptive).
    Also returns the share of forced abstentions (``-inf``) per role.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    role = np.asarray(roles, dtype=object).reshape(-1)
    a, b = s[role == source], s[role == target]
    fa, fb = a[np.isfinite(a)], b[np.isfinite(b)]
    if fa.size == 0 or fb.size == 0:
        stat = pval = float("nan")
    else:
        res = stats.ks_2samp(fa, fb)
        stat, pval = float(res.statistic), float(res.pvalue)
    return {"ks_statistic": stat, "ks_pvalue": pval, "n_source": int(a.size), "n_target": int(b.size),
            "forced_abstention_source": float(np.mean(~np.isfinite(a))) if a.size else float("nan"),
            "forced_abstention_target": float(np.mean(~np.isfinite(b))) if b.size else float("nan")}


# ------------------------------------------------------------------ H6c


def h6c_population(
    items: pd.DataFrame | str | Path | None = None,
    *,
    subset: str | None = H6C_SUBSET,
    rule_v: bool = True,
    half_col: str = "umrg6k_half",
    cluster_col: str = "volume_group",
) -> pd.DataFrame:
    """Items of the H6c population (plan Sec. 2.6, 11.4).

    ``subset`` items (default ``clean_MedReasoner``; ``None`` or ``"full"``:
    all items) of the item table (default: :func:`benchmark.items.load_analysis_items`
    with ``rule_v``), restricted to the U-MRG-6K halves, with the volume
    groups that have items in both halves *within this population* dropped.
    A given table gets rule V applied (idempotent) when ``rule_v``, and the
    ``half_col`` column from ``docs/checks/umrg6k_items.csv`` when it lacks
    one. The number of dropped groups is in ``attrs["n_shared_groups_dropped"]``.

    Rule-V sizes (6K half -> complement, items / groups): ``clean_MedReasoner``
    571 / 343 -> 571 / 223 (35 shared groups dropped), ``full`` 1,060 / 587 ->
    1,088 / 337 (44), ``clean_shared_strict`` 272 / 188 -> 381 / 142 (14).
    """
    if items is None:
        df = load_analysis_items(rule_v=rule_v)
    else:
        from .analysis import load_table

        df = load_table(items)
        if "item_id" not in df.columns and "id" in df.columns:
            df = df.rename(columns={"id": "item_id"})
        if rule_v:
            df = apply_rule_v(df)
        if half_col not in df.columns:
            six = umrg6k_test_ids()
            df[half_col] = [UMRG6K_SOURCE if str(i) in six else UMRG6K_TARGET for i in df["item_id"]]
    if subset not in (None, "full"):
        if subset not in df.columns:
            raise ValueError(f"subset column {subset!r} not in the item table")
        df = df[df[subset].astype(bool)]
    df = df[df[half_col].isin([UMRG6K_SOURCE, UMRG6K_TARGET])]
    halves = df.groupby(cluster_col)[half_col].nunique()
    shared = set(halves.index[halves > 1])
    out = df[~df[cluster_col].isin(shared)].reset_index(drop=True)
    out.attrs["n_shared_groups_dropped"] = len(shared)
    return out


def h6c_sizes(population: pd.DataFrame, *, half_col: str = "umrg6k_half", group_col: str = "group6",
              cluster_col: str = "volume_group") -> pd.DataFrame:
    """Items and volume groups per half and group6 cell (plus ``"ALL"``) of an H6c population,
    with the calibration volumes ``floor(G_c / 2)`` per cell (plan Sec. 2.6 tables, Sec. 11.4 n)."""
    rows = []
    for half in (UMRG6K_SOURCE, UMRG6K_TARGET):
        part = population[population[half_col] == half]
        per_cell = part.groupby(group_col)[cluster_col].nunique()
        for cell, sub in [*part.groupby(group_col, sort=False), ("ALL", part)]:
            n_g = int(sub[cluster_col].nunique())
            n_cal = int((per_cell // 2).sum()) if cell == "ALL" else n_g // 2
            rows.append({"half": half, "group": cell, "items": int(len(sub)), "groups": n_g, "n_cal_volumes": n_cal})
    return pd.DataFrame(rows)


def h6c_splits(
    scores: ArrayLike,
    losses: ArrayLike,
    clusters: ArrayLike,
    groups: ArrayLike,
    halves: ArrayLike,
    *,
    alpha: float,
    delta: float,
    source: Any = UMRG6K_SOURCE,
    target: Any = UMRG6K_TARGET,
    **kwargs: Any,
) -> pd.DataFrame:
    """H6c (plan Sec. 11.4): :func:`shift_splits` with ``roles = halves`` (the
    ``umrg6k_half`` labels), source ``"6K"`` and target ``"complement"``, both
    arms, ``R = 200``, ``seed = 20261104``, floor rounding (defaults of
    :func:`shift_splits`). Pass the H6c population (:func:`h6c_population`);
    shared volume groups are dropped either way. The reverse direction
    (descriptive companion) swaps ``source`` and ``target``."""
    return shift_splits(scores, losses, clusters, groups, halves, source=source, target=target, alpha=alpha,
                        delta=delta, **kwargs)


def h6c_from_table(
    data: pd.DataFrame,
    signal: str,
    *,
    alpha: float,
    delta: float,
    tau: float = 0.5,
    items: pd.DataFrame | str | Path | None = None,
    subset: str | None = H6C_SUBSET,
    rule_v: bool = True,
    orientation_overrides: dict[str, int] | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """H6c on the per-item table of :func:`rgcal.analysis.analyze` (``AnalysisResult.data``).

    For every ``(model, run_id)`` in ``data``: keep the items of
    :func:`h6c_population` (``subset``, rule V, shared groups dropped), build
    the confidence of ``signal`` exactly as ``analyze`` does
    (:func:`rgcal.analysis.confidence_scores`, forced abstentions ``-inf``),
    the loss ``1{dice < tau}``, and run :func:`h6c_splits`. Adds ``run_id``,
    ``model``, ``signal`` and ``tau`` columns. ``data``'s ``cluster`` must be
    the population's ``volume_group`` (``analyze`` with rule V, the default).
    """
    from .analysis import confidence_scores

    pop = h6c_population(items, subset=subset, rule_v=rule_v)
    frames = []
    keys = [c for c in ("model", "run_id") if c in data.columns]
    for key, part in (data.groupby(keys, sort=False) if keys else [((), data)]):
        d = part.merge(pop[["item_id", "umrg6k_half", "volume_group"]], on="item_id", how="inner")
        if d.empty:
            raise ValueError(f"no item of the H6c population in the table for {key!r}")
        if not (d["cluster"].astype(str) == d["volume_group"].astype(str)).all():
            raise ValueError("the table's clusters are not the rule-V volume groups; run analyze with rule V")
        conf = confidence_scores(d, signal, orientation_overrides=orientation_overrides)
        loss = (d["dice"].to_numpy(dtype=float) < float(tau)).astype(float)
        res = h6c_splits(conf, loss, d["cluster"].to_numpy(), d["group"].to_numpy(object),
                         d["umrg6k_half"].to_numpy(object), alpha=alpha, delta=delta, **kwargs)
        ident = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        frames.append(res.assign(**ident, signal=signal, tau=float(tau)))
    return pd.concat(frames, ignore_index=True)
