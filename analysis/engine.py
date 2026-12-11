"""Split engine: the plan's split studies for several signals in one pass (Sec. 10.2-10.3, 10.7,
10.8a, 11.3-11.4, 13).

Why a separate engine
---------------------
The nested volume bootstrap of Sec. 13 runs every split-based endpoint ``B x R_inner = 500 x 50``
times, and the key secondary ``U_c`` (Sec. 10.7) and the frontier ``U(tau, c)`` (Sec. 10.8a) must
use the *same* calibration units as the primary certificate. :func:`rgcal.evaluate.evaluate_splits`
and :func:`rgcal.shift.shift_splits` produce one pandas table per split and signal, which is too
slow for that and does not expose the units. This module re-implements their loops with numpy and
calls rgcal for every statistical step:

* split ``r`` draws everything from ``rgcal.seeds.split_rng(seed, r)`` in rgcal's order: the
  volume-disjoint split (:func:`rgcal.clusters.cluster_split`, stratified by group6, ``floor``
  rounding), then one item per calibration volume (:func:`rgcal.clusters.one_per_cluster`). The
  draws depend on the layout only, never on the scores, so one draw serves every signal and
  ``alpha`` and equals what rgcal draws for each of them separately;
* the grid is :func:`rgcal.ltt.coverage_grid` of the deployment half (volume-weighted), truncated
  at :func:`rgcal.ltt.start_index` exactly as :func:`rgcal.ltt.deployment_grid`, and certified
  with :func:`rgcal.ltt.ltt_certify` (``start="top"``, ``min_accept=1``; Sec. 10.3 item 5);
* realised coverage and selective risk use rgcal's arithmetic (``per_group_report``), cluster
  weights within each cell and over ``"ALL"``.

``tests/test_analysis_engine.py`` checks that :func:`pooled_study` reproduces
``evaluate_splits(..., mode="one_per_cluster", grid="deployment", rounding="floor")`` (pooled and
Mondrian) and that :func:`shift_study` reproduces ``shift_splits`` value for value.

What is computed per split (pooled study)
-----------------------------------------
For every signal and ``alpha``: the certified threshold and the realised coverage / selective risk
on the deployment half, per group6 cell and for ``"ALL"`` (C-bar, f+, v-hat, ``E_g``; Sec. 10.6,
10.9, 11.3). Per signal, independent of ``alpha``: for each fixed coverage ``c`` of ``C10``, the
deployment threshold ``lambda_c`` (label-free, Sec. 10.7), the answered calibration units and their
errors, the Clopper-Pearson bound ``U_c`` at ``1 - delta / 10``, the realised deployment risk at
``lambda_c``; the frontier bounds ``U(tau, c)`` at ``1 - delta / 40`` for each ``tau`` of the
frontier (Sec. 10.8a); and the per-cell realised risk at the fixed coverage 0.20 (the H5 fallback,
Sec. 11.3). Optionally the Mondrian certificates (one per cell at ``delta``, each from its own
deployment-half grid; Sec. 11.3), drawn exactly as :func:`rgcal.calibration.mondrian_calibrate`.

Nested bootstrap
----------------
:func:`nested_bootstrap` resamples volumes (replicate ``b``: ``bootstrap_rng(seed, b)``; every copy
gets a new ID) and runs a statistic on each resample with ``R_inner`` splits drawn on the
*original* volume IDs (``split_on``), so all copies of a volume land on the same side, and one item
is drawn per copy in calibration (Sec. 13; ``docs/amendments_pending/rgcal.md`` A3).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from rgcal.clusters import Rounding, cluster_split, cluster_weights, encode, one_per_cluster
from rgcal.evaluate import _split_labels
from rgcal.ltt import _as_coverages, acceptance_counts, coverage_grid, ltt_certify, start_index
from rgcal.pvalues import clopper_pearson_upper
from rgcal.seeds import bootstrap_rng, split_rng

from .plan import (
    ALPHA,
    C10,
    DELTA,
    FIXED_COVERAGE,
    FRONTIER_ALPHAS,
    FRONTIER_BONFERRONI,
    FRONTIER_TAUS,
    PLAN_SEED,
    START_MULT,
    TAU,
    UCB_BONFERRONI,
)
from .stats import Resample, nanmean, resample_volumes

__all__ = [
    "ALL",
    "PooledArrays",
    "pooled_study",
    "pooled_statistics",
    "pooled_split_table",
    "ShiftArrays",
    "shift_study",
    "shift_statistics",
    "shift_split_table",
    "nested_bootstrap",
    "certify_on_grid",
]

#: Label of the row that pools every cell.
ALL = "ALL"
_LTT_FIXED: dict[str, Any] = {"start": "top", "min_accept": 1, "min_accept_frac": 0.0}


# ----------------------------------------------------------------------------------- helpers


def _realised(acc: NDArray[np.bool_], loss: NDArray[np.float64], w: NDArray[np.float64]
              ) -> tuple[int, float, float, float, float]:
    """``(n_accepted, coverage, risk, coverage_cw, risk_cw)`` with the arithmetic of
    :func:`rgcal.calibration._realised` (NaN risk when nothing is answered; NaN coverage when the
    group is empty)."""
    n = int(acc.size)
    n_acc = int(acc.sum())
    risk = float(loss[acc].mean()) if n_acc else float("nan")
    cov = n_acc / n if n else float("nan")
    cov_cw = risk_cw = float("nan")
    if n:
        wa = float(w[acc].sum())
        cov_cw = wa / float(w.sum())
        if wa > 0:
            risk_cw = float((w * loss)[acc].sum() / wa)
    return n_acc, cov, risk, cov_cw, risk_cw


def _within_weights(clusters: NDArray[Any], cell_codes: NDArray[np.int64]) -> NDArray[np.float64]:
    """Cluster weights computed within each cell (``1 / #items of the cluster in the cell``), the
    weights :func:`rgcal.calibration.per_group_report` uses for a cell's row."""
    c_codes, _ = encode(clusters)
    pair = c_codes.astype(np.int64) * (int(cell_codes.max(initial=0)) + 1) + cell_codes
    return cluster_weights(pair)


def _truncate(lam_full: NDArray[np.float64], j0: int | None) -> NDArray[np.float64]:
    """:func:`rgcal.ltt.deployment_grid`'s post-processing of the full coverage grid."""
    if j0 is None:
        return np.zeros(0, dtype=np.float64)
    lam = lam_full[j0:]
    lam = lam[~np.isnan(lam)]
    if lam.size:
        lam = lam[np.concatenate(([True], lam[1:] != lam[:-1]))]
    return lam


def certify_on_grid(s_units: NDArray[np.float64], e_units: NDArray[np.float64], alpha: float, delta: float,
                    lam: NDArray[np.float64]) -> tuple[float, bool, str]:
    """``(threshold, certified, reason)`` of the plan's certificate on a given truncated grid
    (Sec. 10.3 item 5); threshold NaN when nothing is certified."""
    cert = ltt_certify(s_units, e_units, alpha, delta, grid=lam, **_LTT_FIXED)
    return (float("nan") if cert.threshold is None else float(cert.threshold)), cert.certified, cert.reason


def _accept(s: NDArray[np.float64], thr: float) -> NDArray[np.bool_]:
    """``s >= thr``; nothing when ``thr`` is NaN (uncertified, or no finite deployment score)."""
    if np.isnan(thr):
        return np.zeros(s.shape, dtype=bool)
    return s >= thr


def _as_score_matrix(scores: Mapping[str, ArrayLike], n: int) -> tuple[list[str], NDArray[np.float64]]:
    names = list(scores)
    if not names:
        raise ValueError("need at least one signal")
    mat = np.vstack([np.asarray(scores[k], dtype=np.float64).reshape(-1) for k in names])
    if mat.shape[1] != n:
        raise ValueError("every signal needs one score per item")
    if np.isnan(mat).any():
        raise ValueError("scores contain NaN; map missing signals to -inf first (rgcal.confidence_scores)")
    return names, mat


def _cell_list(groups: NDArray[np.object_], cells: Sequence[Any] | None) -> list[Any]:
    present = list(pd.unique(pd.Series(groups)))
    if cells is None:
        return present
    out = list(cells)
    return out + [c for c in present if c not in out]


def _cell_codes(groups: NDArray[np.object_], cells: Sequence[Any]) -> NDArray[np.int64]:
    index = {c: i for i, c in enumerate(cells)}
    return np.array([index[x] for x in groups], dtype=np.int64)


# ------------------------------------------------------------------------------ pooled study


@dataclass(eq=False)
class PooledArrays:
    """Per-split results of :func:`pooled_study`. Axes: ``R`` splits, ``S`` signals, ``A``
    alphas, ``G1`` = cells + ``"ALL"`` (last), ``C`` fixed coverages, ``T`` frontier taus.

    NaN marks "nothing answered" (risks) or "uncertified" (thresholds).
    """

    signals: list[str]
    alphas: list[float]
    cells: list[Any]
    tau: float
    delta: float
    levels: NDArray[np.float64]
    frontier_taus: list[float]
    ucb_delta: float
    frontier_delta: float
    fixed_coverage: float
    n_units: NDArray[np.int64]                 # (R,) calibration units (= calibration volumes)
    n_cal_items: NDArray[np.int64]             # (R,) items of the calibration volumes
    n_test: NDArray[np.int64]                  # (R, G1) deployment items
    n_test_volumes: NDArray[np.int64]          # (R, G1) deployment volumes
    start_cov: NDArray[np.float64]             # (R, A) c_{j0}
    thr: NDArray[np.float64]                   # (R, S, A)
    certified: NDArray[np.bool_]               # (R, S, A)
    n_acc: NDArray[np.int64]                   # (R, S, A, G1)
    cov: NDArray[np.float64]                   # (R, S, A, G1) item-weighted
    risk: NDArray[np.float64]
    cov_cw: NDArray[np.float64]                # (R, S, A, G1) volume-weighted (the guarantee's law)
    risk_cw: NDArray[np.float64]
    ucb_lam: NDArray[np.float64]               # (R, S, C) lambda_c from the deployment half
    ucb_n: NDArray[np.int64]                   # (R, S, C) answered calibration units at lambda_c
    ucb_k: NDArray[np.int64]                   # (R, S, C) their errors (tau)
    ucb: NDArray[np.float64]                   # (R, S, C) U_c at 1 - ucb_delta
    dep_cov_cw: NDArray[np.float64]            # (R, S, C) realised deployment coverage at lambda_c
    dep_risk_cw: NDArray[np.float64]           # (R, S, C) realised deployment risk at lambda_c
    fixed_lam: NDArray[np.float64]             # (R, S) lambda at the fixed coverage
    fixed_ucb: NDArray[np.float64]             # (R, S) U at the fixed coverage (1 - ucb_delta)
    fixed_cov_cw: NDArray[np.float64]          # (R, S, G1)
    fixed_risk_cw: NDArray[np.float64]         # (R, S, G1)
    fr_k: NDArray[np.int64]                    # (R, S, T, C) errors at tau among answered units
    fr_ucb: NDArray[np.float64]                # (R, S, T, C) U(tau, c) at 1 - frontier_delta
    mondrian: dict[str, NDArray[Any]] | None = field(default=None)

    @property
    def R(self) -> int:
        return int(self.thr.shape[0])

    @property
    def groups(self) -> list[Any]:
        return [*self.cells, ALL]


def pooled_study(
    scores: Mapping[str, ArrayLike],
    dice: ArrayLike,
    clusters: ArrayLike,
    groups: ArrayLike,
    *,
    tau: float = TAU,
    alphas: Sequence[float] = (ALPHA,),
    delta: float = DELTA,
    R: int = 200,
    seed: int = PLAN_SEED,
    cal_frac: float = 0.5,
    rounding: Rounding = "floor",
    stratify: bool = True,
    start_mult: float = START_MULT,
    ucb_levels: Sequence[float] = C10,
    ucb_delta: float | None = None,
    frontier_taus: Sequence[float] = FRONTIER_TAUS,
    frontier_delta: float | None = None,
    fixed_coverage: float = FIXED_COVERAGE,
    mondrian: bool = False,
    cells: Sequence[Any] | None = None,
    split_on: ArrayLike | None = None,
) -> PooledArrays:
    """The plan's pooled split study (Sec. 10.2-10.3) with ``U_c``, the frontier and, optionally,
    Mondrian, for every signal in ``scores`` (module docstring).

    Parameters
    ----------
    scores
        Signal name -> confidence per item (higher = more confident; ``-inf`` = forced
        abstention, Sec. 6.2). NaN is not allowed.
    dice
        Greedy Dice per item; the loss is ``1{Dice < tau}`` (frontier: each ``tau`` of
        ``frontier_taus``).
    clusters, groups
        Volume group and group6 cell per item. With ``split_on`` (nested bootstrap) ``clusters``
        are the copy IDs.
    alphas, delta
        Certificate levels; one certificate per ``alpha``.
    R, seed, cal_frac, rounding, stratify
        Split ``r`` uses ``default_rng(seed + r)``; ``floor(G_c / 2)`` calibration volumes per
        cell (``rounding="floor"``, Sec. 10.2). ``stratify=False`` is the unstratified
        sensitivity analysis.
    ucb_levels, ucb_delta
        Fixed coverages and the per-bound level of ``U_c`` (default ``C10`` and ``delta / 10``).
    frontier_taus, frontier_delta
        Frontier thresholds and per-bound level (default Sec. 10.8a: ``delta / 40``).
    fixed_coverage
        Coverage of the H5 fallback rule (Sec. 11.3; 0.20).
    mondrian
        Also certify each cell separately at ``delta`` (Sec. 11.3). Per-cell draws follow the
        order of ``cells`` (default: first appearance, as rgcal).
    cells
        Cell order of the outputs (default: order of first appearance).
    split_on
        Original volume per item (nested bootstrap; :func:`rgcal.evaluate._split_labels`).
    """
    d = np.asarray(dice, dtype=np.float64).reshape(-1)
    n = d.size
    names, smat = _as_score_matrix(scores, n)
    cl = np.asarray(clusters).reshape(-1)
    g = np.asarray(groups, dtype=object).reshape(-1)
    if cl.size != n or g.size != n:
        raise ValueError("dice, clusters and groups must have one value per item")
    if np.isnan(d).any():
        raise ValueError("dice contains NaN")
    cell_names = _cell_list(g, cells)
    G = len(cell_names)
    gc = _cell_codes(g, cell_names)
    labels = _split_labels(cl, split_on)
    strata = g if stratify else None
    levels = _as_coverages(None)
    ulev = np.asarray(ucb_levels, dtype=np.float64)
    udelta = float(delta) / UCB_BONFERRONI if ucb_delta is None else float(ucb_delta)
    fdelta = float(delta) / FRONTIER_BONFERRONI if frontier_delta is None else float(frontier_delta)
    taus = [float(t) for t in frontier_taus]
    e = (d < float(tau)).astype(np.float64)
    e_tau = np.vstack([(d < t).astype(np.float64) for t in taus]) if taus else np.zeros((0, n))
    al = [float(a) for a in alphas]
    S, A, C, T, G1 = len(names), len(al), ulev.size, len(taus), G + 1

    def full(shape: tuple[int, ...], fill: Any = np.nan, dtype: Any = np.float64) -> NDArray[Any]:
        return np.full(shape, fill, dtype=dtype)

    out: dict[str, NDArray[Any]] = {
        "n_units": full((R,), 0, np.int64), "n_cal_items": full((R,), 0, np.int64),
        "n_test": full((R, G1), 0, np.int64), "n_test_volumes": full((R, G1), 0, np.int64),
        "start_cov": full((R, A)), "thr": full((R, S, A)), "certified": full((R, S, A), False, bool),
        "n_acc": full((R, S, A, G1), 0, np.int64), "cov": full((R, S, A, G1)), "risk": full((R, S, A, G1)),
        "cov_cw": full((R, S, A, G1)), "risk_cw": full((R, S, A, G1)),
        "ucb_lam": full((R, S, C)), "ucb_n": full((R, S, C), 0, np.int64), "ucb_k": full((R, S, C), 0, np.int64),
        "ucb": full((R, S, C)), "dep_cov_cw": full((R, S, C)), "dep_risk_cw": full((R, S, C)),
        "fixed_lam": full((R, S)), "fixed_ucb": full((R, S)), "fixed_cov_cw": full((R, S, G1)),
        "fixed_risk_cw": full((R, S, G1)), "fr_k": full((R, S, T, C), 0, np.int64), "fr_ucb": full((R, S, T, C)),
    }
    mon: dict[str, NDArray[Any]] | None = None
    if mondrian:
        mon = {"thr": full((R, S, A, G)), "certified": full((R, S, A, G), False, bool),
               "reason": full((R, S, A, G), "", object), "start_cov": full((R, A, G)),
               "n_units": full((R, G), 0, np.int64), "n_acc": full((R, S, A, G1), 0, np.int64),
               "cov_cw": full((R, S, A, G1)), "risk_cw": full((R, S, A, G1)), "risk": full((R, S, A, G1)),
               "cov": full((R, S, A, G1))}

    for r in range(int(R)):
        rng = split_rng(seed, r)
        cal, test = cluster_split(labels, cal_frac, rng, stratify=strata, rounding=rounding)
        state = rng.bit_generator.state if mondrian else None
        units = cal[one_per_cluster(cl[cal], rng)]
        n_u = int(units.size)
        out["n_units"][r] = n_u
        out["n_cal_items"][r] = int(cal.size)
        cl_t, gc_t, e_t = cl[test], gc[test], e[test]
        w_all = cluster_weights(cl_t) if test.size else np.zeros(0)
        w_cell = _within_weights(cl_t, gc_t) if test.size else np.zeros(0)
        masks = [gc_t == k for k in range(G)]
        for k in range(G):
            out["n_test"][r, k] = int(masks[k].sum())
            out["n_test_volumes"][r, k] = int(encode(cl_t[masks[k]])[1].size)
        out["n_test"][r, G] = int(test.size)
        out["n_test_volumes"][r, G] = int(encode(cl_t)[1].size)
        e_u = e[units]
        j0s = [start_index(n_u, a, delta, mult=start_mult, coverages=levels) for a in al]
        for ai, j0 in enumerate(j0s):
            out["start_cov"][r, ai] = np.nan if j0 is None else float(levels[j0])

        def realise(acc: NDArray[np.bool_], loss: NDArray[np.float64]) -> list[tuple[int, float, float, float, float]]:
            rows = [_realised(acc[m], loss[m], w_cell[m]) for m in masks]
            rows.append(_realised(acc, loss, w_all))
            return rows

        for si in range(S):
            s_t = smat[si, test]
            s_u = smat[si, units]
            lam_full = coverage_grid(s_t, levels, w_all) if test.size else np.full(levels.size, np.nan)
            for ai, alpha in enumerate(al):
                thr, ok, _ = certify_on_grid(s_u, e_u, alpha, delta, _truncate(lam_full, j0s[ai]))
                out["thr"][r, si, ai], out["certified"][r, si, ai] = thr, ok
                for k, (na, cv, rk, cw, rw) in enumerate(realise(_accept(s_t, thr), e_t)):
                    out["n_acc"][r, si, ai, k] = na
                    out["cov"][r, si, ai, k], out["risk"][r, si, ai, k] = cv, rk
                    out["cov_cw"][r, si, ai, k], out["risk_cw"][r, si, ai, k] = cw, rw
            # Key secondary U_c and frontier on the same units (alpha-free).
            lam_c = coverage_grid(s_t, ulev, w_all) if test.size else np.full(C, np.nan)
            safe = np.where(np.isnan(lam_c), np.inf, lam_c)
            n_c, k_c = acceptance_counts(s_u, e_u, safe)
            out["ucb_lam"][r, si] = lam_c
            out["ucb_n"][r, si], out["ucb_k"][r, si] = n_c, np.rint(k_c).astype(np.int64)
            out["ucb"][r, si] = clopper_pearson_upper(np.rint(k_c), n_c, udelta)
            for ci in range(C):
                _, _, _, cw, rw = _realised(_accept(s_t, lam_c[ci]), e_t, w_all) if test.size else (0, 0, 0, np.nan, np.nan)
                out["dep_cov_cw"][r, si, ci], out["dep_risk_cw"][r, si, ci] = cw, rw
            for ti in range(T):
                _, kt = acceptance_counts(s_u, e_tau[ti][units], safe)
                out["fr_k"][r, si, ti] = np.rint(kt).astype(np.int64)
                out["fr_ucb"][r, si, ti] = clopper_pearson_upper(np.rint(kt), n_c, fdelta)
            lam_f = float(coverage_grid(s_t, [fixed_coverage], w_all)[0]) if test.size else float("nan")
            acc_u = _accept(s_u, lam_f)
            out["fixed_lam"][r, si] = lam_f
            out["fixed_ucb"][r, si] = float(clopper_pearson_upper(float(e_u[acc_u].sum()), int(acc_u.sum()), udelta))
            for k, (_, _, _, cw, rw) in enumerate(realise(_accept(s_t, lam_f), e_t)):
                out["fixed_cov_cw"][r, si, k], out["fixed_risk_cw"][r, si, k] = cw, rw

        if mon is not None:
            rng.bit_generator.state = state  # rgcal runs Mondrian from the post-split state
            g_cal, gc_test = gc[cal], gc_t
            units_m: list[NDArray[np.int64]] = []
            for k in range(G):
                mc = cal[g_cal == k]
                units_m.append(mc[one_per_cluster(cl[mc], rng)] if mc.size else mc)
                mon["n_units"][r, k] = int(units_m[k].size)
            w_m = [cluster_weights(cl_t[masks[k]]) if masks[k].any() else None for k in range(G)]
            for si in range(S):
                s_t = smat[si, test]
                for ai, alpha in enumerate(al):
                    acc = np.zeros(test.size, dtype=bool)
                    for k in range(G):
                        uk = units_m[k]
                        j0 = start_index(int(uk.size), alpha, delta, mult=start_mult, coverages=levels)
                        mon["start_cov"][r, ai, k] = np.nan if j0 is None else float(levels[j0])
                        st_k = s_t[masks[k]]
                        lam_k = coverage_grid(st_k, levels, w_m[k]) if masks[k].any() else np.full(levels.size, np.nan)
                        cert = ltt_certify(smat[si, uk], e[uk], alpha, delta, grid=_truncate(lam_k, j0), **_LTT_FIXED)
                        thr = float("nan") if cert.threshold is None else float(cert.threshold)
                        mon["thr"][r, si, ai, k], mon["certified"][r, si, ai, k] = thr, cert.certified
                        mon["reason"][r, si, ai, k] = cert.reason
                        acc[masks[k]] = _accept(st_k, thr)
                    for k, (na, cv, rk, cw, rw) in enumerate(realise(acc, e_t)):
                        mon["n_acc"][r, si, ai, k] = na
                        mon["cov"][r, si, ai, k], mon["risk"][r, si, ai, k] = cv, rk
                        mon["cov_cw"][r, si, ai, k], mon["risk_cw"][r, si, ai, k] = cw, rw
            del gc_test

    return PooledArrays(signals=names, alphas=al, cells=cell_names, tau=float(tau), delta=float(delta),
                        levels=ulev, frontier_taus=taus, ucb_delta=udelta, frontier_delta=fdelta,
                        fixed_coverage=float(fixed_coverage), mondrian=mon, **out)


def _nanmean(x: NDArray[np.float64], axis: int = 0) -> NDArray[np.float64]:
    """Mean over ``axis`` ignoring NaN (NaN when all are NaN), without warnings."""
    return nanmean(x, axis=axis)


def cstar(ucb: NDArray[np.float64], levels: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    """Frontier ``c*(tau, alpha) = max{c : U(tau, c) <= alpha}`` (0 if none) along the last axis
    (Sec. 10.8a)."""
    ok = ucb <= float(alpha)
    idx = np.where(ok, np.arange(levels.size), -1).max(axis=-1)
    return np.where(idx >= 0, levels[np.maximum(idx, 0)], 0.0)


def pooled_statistics(arr: PooledArrays, frontier_alphas: Sequence[float] = FRONTIER_ALPHAS) -> dict[str, NDArray[np.float64]]:
    """Split-averaged statistics of a :class:`PooledArrays` (one set per dataset or bootstrap
    replicate).

    * ``cbar`` (S, A): mean volume-weighted deployment coverage of the ``"ALL"`` row (0 when
      uncertified), the primary endpoint C-bar (Sec. 10.6); ``fplus`` (S, A): fraction certified.
    * ``risk_answered`` (S, A): mean realised risk over the splits that answered.
    * ``vhat`` (S, A): fraction of splits whose realised risk exceeds alpha (H3, Sec. 10.9).
    * ``E`` (S, A, G1): mean over splits that answered in the cell of (realised cell risk at the
      pooled threshold) - alpha (H5, Sec. 11.3); ``n_answered`` (S, A, G1) such splits.
    * ``E_fixed`` (S, G1): mean of (realised cell risk at the pooled ``lambda_0.20``) -
      ``U_0.20`` (the H5 fallback); ``fixed_cov_cw`` (S, G1).
    * ``ucb_mean`` (S, C): mean ``U_c`` (Sec. 10.7); ``ucb_exceed`` (S, C): fraction of splits
      whose realised deployment risk at ``lambda_c`` exceeds ``U_c`` (H3 fallback).
    * ``fr_ucb_mean`` (S, T, C) and ``cstar_mean`` (S, T, len(frontier_alphas)) (Sec. 10.8a).
    """
    al = np.asarray(arr.alphas)
    rc = arr.risk_cw
    viol = np.where(np.isnan(rc), False, rc > al[None, None, :, None])
    with np.errstate(invalid="ignore"):
        exceed = np.where(np.isnan(arr.dep_risk_cw), False, arr.dep_risk_cw > arr.ucb)
    fr = arr.fr_ucb
    cs = np.stack([cstar(fr, arr.levels, a) for a in frontier_alphas], axis=-1) if fr.size else \
        np.zeros(fr.shape[:-1] + (len(frontier_alphas),))
    return {
        "cbar": np.nan_to_num(arr.cov_cw[..., -1], nan=0.0).mean(axis=0),
        "fplus": arr.certified.mean(axis=0),
        "risk_answered": _nanmean(rc[..., -1]),
        "vhat": viol[..., -1].mean(axis=0),
        "E": _nanmean(rc) - al[None, :, None],
        "n_answered": (~np.isnan(rc)).sum(axis=0).astype(np.float64),
        "cov_cw_mean": np.nan_to_num(arr.cov_cw, nan=0.0).mean(axis=0),
        "E_fixed": _nanmean(arr.fixed_risk_cw - arr.fixed_ucb[..., None]),
        "fixed_cov_cw": _nanmean(arr.fixed_cov_cw),
        "fixed_ucb_mean": arr.fixed_ucb.mean(axis=0),
        "ucb_mean": arr.ucb.mean(axis=0),
        "ucb_exceed": exceed.mean(axis=0),
        "dep_risk_mean": _nanmean(arr.dep_risk_cw),
        "fr_ucb_mean": fr.mean(axis=0),
        "cstar_mean": cs.mean(axis=0),
        "cstar_pos": (cs > 0).mean(axis=0),
    }


def _units(arr: PooledArrays, mon: dict[str, NDArray[Any]] | None, r: int, k: int, is_all: bool) -> int:
    """Calibration units of a split-table row (Mondrian: the cell's own, summed for ``"ALL"``)."""
    if mon is None:
        return int(arr.n_units[r])
    return int(mon["n_units"][r].sum()) if is_all else int(mon["n_units"][r, k])


def pooled_split_table(arr: PooledArrays, *, mondrian: bool = False) -> pd.DataFrame:
    """Tidy per-split table (one row per split, signal, alpha and group), with the columns of
    :func:`rgcal.evaluate.evaluate_splits` that the engine computes. ``mondrian=True`` tabulates
    the Mondrian certificates instead (``scheme="mondrian"``)."""
    R, S, A = arr.thr.shape
    groups = arr.groups
    rows = []
    src = arr.mondrian if mondrian else None
    if mondrian and src is None:
        raise ValueError("the study was run without mondrian=True")
    for r in range(R):
        for si, sig in enumerate(arr.signals):
            for ai, a in enumerate(arr.alphas):
                for k, grp in enumerate(groups):
                    is_all = k == len(groups) - 1
                    if mondrian:
                        assert src is not None
                        thr = np.nan if is_all else src["thr"][r, si, ai, k]
                        cert = bool(src["certified"][r, si, ai].any()) if is_all else bool(src["certified"][r, si, ai, k])
                        start = np.nan if is_all else src["start_cov"][r, ai, k]
                        res = src
                    else:
                        thr, cert, start = arr.thr[r, si, ai], bool(arr.certified[r, si, ai]), arr.start_cov[r, ai]
                        res = {"n_acc": arr.n_acc, "cov": arr.cov, "risk": arr.risk, "cov_cw": arr.cov_cw,
                               "risk_cw": arr.risk_cw}
                    rw = float(res["risk_cw"][r, si, ai, k])
                    rows.append({
                        "split": r, "signal": sig, "alpha": a, "delta": arr.delta, "tau": arr.tau,
                        "scheme": "mondrian" if mondrian else "pooled", "group": grp, "threshold": thr,
                        "certified": cert, "start_coverage": start,
                        "n_cal_used": _units(arr, src, r, k, is_all),
                        "n_test": int(arr.n_test[r, k]), "n_clusters": int(arr.n_test_volumes[r, k]),
                        "n_accepted": int(res["n_acc"][r, si, ai, k]), "coverage": float(res["cov"][r, si, ai, k]),
                        "risk": float(res["risk"][r, si, ai, k]), "coverage_cw": float(res["cov_cw"][r, si, ai, k]),
                        "risk_cw": rw, "violation_cw": bool(not np.isnan(rw) and rw > a),
                    })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- shift study


@dataclass(eq=False)
class ShiftArrays:
    """Per-split results of :func:`shift_study`. Axes: ``R``, ``M`` arms (``"shift"``, then
    ``"within_target"`` if run), ``S`` signals, ``A`` alphas, ``G1`` = target cells + ``"ALL"``."""

    signals: list[str]
    alphas: list[float]
    arms: list[str]
    cells: list[Any]
    tau: float
    delta: float
    ucb_delta: float
    fixed_coverage: float | None
    n_shared_dropped: int
    n_units: NDArray[np.int64]          # (R, M)
    n_cal_items: NDArray[np.int64]      # (R, M)
    start_cov: NDArray[np.float64]      # (R, M, A)
    thr: NDArray[np.float64]            # (R, M, S, A)
    certified: NDArray[np.bool_]        # (R, M, S, A)
    n_acc: NDArray[np.int64]            # (R, M, S, A, G1)
    cov_cw: NDArray[np.float64]         # (R, M, S, A, G1)
    risk_cw: NDArray[np.float64]        # (R, M, S, A, G1)
    fixed_lam: NDArray[np.float64]      # (R, S)
    fixed_ucb: NDArray[np.float64]      # (R, M, S)
    fixed_cal_n: NDArray[np.int64]      # (R, M, S)
    fixed_cal_k: NDArray[np.float64]    # (R, M, S)
    fixed_cov_cw: NDArray[np.float64]   # (R, S, G1)
    fixed_risk_cw: NDArray[np.float64]  # (R, S, G1)

    @property
    def groups(self) -> list[Any]:
        return [*self.cells, ALL]


def shift_study(
    scores: Mapping[str, ArrayLike],
    dice: ArrayLike,
    clusters: ArrayLike,
    groups: ArrayLike,
    roles: ArrayLike,
    *,
    source: Any = "source",
    target: Any = "target",
    tau: float = TAU,
    alphas: Sequence[float] = (ALPHA,),
    delta: float = DELTA,
    R: int = 200,
    seed: int = PLAN_SEED,
    cal_frac: float = 0.5,
    rounding: Rounding = "floor",
    start_mult: float = START_MULT,
    within: bool = True,
    fixed_coverage: float | None = None,
    ucb_delta: float | None = None,
    split_on: ArrayLike | None = None,
) -> ShiftArrays:
    """Source -> target shift with a target-deployment half (Sec. 11.4), for several signals and
    alphas at once; the design and draw order of :func:`rgcal.shift.shift_splits` (volume groups
    with items in both roles are dropped, as there).

    Per split: target split 50/50 by group6 (calibration / deployment half), a 50% source split
    by group6, one item per volume in each arm; both arms certified on the target-deployment
    half's grid and applied to it. ``fixed_coverage`` adds the fallback rule ``lambda_c`` (the
    same for both arms) with each arm's ``U_c`` at ``1 - ucb_delta`` (default ``delta / 10``).
    """
    d = np.asarray(dice, dtype=np.float64).reshape(-1)
    n = d.size
    names, smat = _as_score_matrix(scores, n)
    cl = np.asarray(clusters).reshape(-1)
    g = np.asarray(groups, dtype=object).reshape(-1)
    role = np.asarray(roles, dtype=object).reshape(-1)
    if not (cl.size == g.size == role.size == n):
        raise ValueError("dice, clusters, groups and roles must have one value per item")
    e = (d < float(tau)).astype(np.float64)
    labels = _split_labels(cl, split_on)
    codes, uniq = encode(cl)
    in_s = np.bincount(codes, weights=(role == source).astype(float), minlength=uniq.size) > 0
    in_t = np.bincount(codes, weights=(role == target).astype(float), minlength=uniq.size) > 0
    shared = (in_s & in_t)[codes]
    n_shared = int(encode(cl[shared])[1].size)
    Sx = np.flatnonzero((role == source) & ~shared)
    Tx = np.flatnonzero((role == target) & ~shared)
    if Sx.size == 0 or Tx.size == 0:
        raise ValueError("the source and the target population must both be non-empty")
    tcells = list(pd.unique(pd.Series(g[Tx])))
    G = len(tcells)
    gc = np.full(n, -1, dtype=np.int64)
    gc[Tx] = _cell_codes(g[Tx], tcells)
    levels = _as_coverages(None)
    udelta = float(delta) / UCB_BONFERRONI if ucb_delta is None else float(ucb_delta)
    al = [float(a) for a in alphas]
    arms = ["shift"] + (["within_target"] if within else [])
    M, S, A, G1 = len(arms), len(names), len(al), G + 1
    f = lambda shape, fill=np.nan, dt=np.float64: np.full(shape, fill, dtype=dt)  # noqa: E731
    out: dict[str, NDArray[Any]] = {
        "n_units": f((R, M), 0, np.int64), "n_cal_items": f((R, M), 0, np.int64), "start_cov": f((R, M, A)),
        "thr": f((R, M, S, A)), "certified": f((R, M, S, A), False, bool), "n_acc": f((R, M, S, A, G1), 0, np.int64),
        "cov_cw": f((R, M, S, A, G1)), "risk_cw": f((R, M, S, A, G1)), "fixed_lam": f((R, S)),
        "fixed_ucb": f((R, M, S)), "fixed_cal_n": f((R, M, S), 0, np.int64), "fixed_cal_k": f((R, M, S)),
        "fixed_cov_cw": f((R, S, G1)), "fixed_risk_cw": f((R, S, G1)),
    }
    for r in range(int(R)):
        rng = split_rng(seed, r)
        tc, td = cluster_split(labels[Tx], cal_frac, rng, stratify=g[Tx], rounding=rounding)
        t_cal, t_dep = Tx[tc], Tx[td]
        sc, _ = cluster_split(labels[Sx], cal_frac, rng, stratify=g[Sx], rounding=rounding)
        arm_cal = [Sx[sc]] + ([t_cal] if within else [])
        cl_d, e_d, gc_d = cl[t_dep], e[t_dep], gc[t_dep]
        w_d = cluster_weights(cl_d) if t_dep.size else np.zeros(0)
        w_c = _within_weights(cl_d, gc_d) if t_dep.size else np.zeros(0)
        masks = [gc_d == k for k in range(G)]

        def realise(acc: NDArray[np.bool_]) -> list[tuple[int, float, float, float, float]]:
            rows = [_realised(acc[m], e_d[m], w_c[m]) for m in masks]
            rows.append(_realised(acc, e_d, w_d))
            return rows

        lam_f = np.full(S, np.nan)
        if fixed_coverage is not None and t_dep.size:
            for si in range(S):
                lam_f[si] = float(coverage_grid(smat[si, t_dep], [float(fixed_coverage)], w_d)[0])
            out["fixed_lam"][r] = lam_f
            for si in range(S):
                for k, (_, _, _, cw, rw) in enumerate(realise(_accept(smat[si, t_dep], lam_f[si]))):
                    out["fixed_cov_cw"][r, si, k], out["fixed_risk_cw"][r, si, k] = cw, rw
        for mi, cal in enumerate(arm_cal):
            units = cal[one_per_cluster(cl[cal], rng)]
            n_u = int(units.size)
            out["n_units"][r, mi], out["n_cal_items"][r, mi] = n_u, int(cal.size)
            j0s = [start_index(n_u, a, delta, mult=start_mult, coverages=levels) for a in al]
            for ai, j0 in enumerate(j0s):
                out["start_cov"][r, mi, ai] = np.nan if j0 is None else float(levels[j0])
            e_u = e[units]
            for si in range(S):
                s_d = smat[si, t_dep]
                s_u = smat[si, units]
                lam_full = coverage_grid(s_d, levels, w_d) if t_dep.size else np.full(levels.size, np.nan)
                for ai, alpha in enumerate(al):
                    thr, ok, _ = certify_on_grid(s_u, e_u, alpha, delta, _truncate(lam_full, j0s[ai]))
                    out["thr"][r, mi, si, ai], out["certified"][r, mi, si, ai] = thr, ok
                    for k, (na, _, _, cw, rw) in enumerate(realise(_accept(s_d, thr))):
                        out["n_acc"][r, mi, si, ai, k] = na
                        out["cov_cw"][r, mi, si, ai, k], out["risk_cw"][r, mi, si, ai, k] = cw, rw
                if fixed_coverage is not None:
                    acc_u = _accept(s_u, lam_f[si]) if np.isfinite(lam_f[si]) else np.zeros(n_u, dtype=bool)
                    na, ke = int(acc_u.sum()), float(e_u[acc_u].sum())
                    out["fixed_cal_n"][r, mi, si], out["fixed_cal_k"][r, mi, si] = na, ke
                    out["fixed_ucb"][r, mi, si] = float(clopper_pearson_upper(ke, na, udelta))
    return ShiftArrays(signals=names, alphas=al, arms=arms, cells=tcells, tau=float(tau), delta=float(delta),
                       ucb_delta=udelta, fixed_coverage=None if fixed_coverage is None else float(fixed_coverage),
                       n_shared_dropped=n_shared, **out)


def shift_statistics(arr: ShiftArrays) -> dict[str, NDArray[np.float64]]:
    """Split-averaged statistics of a :class:`ShiftArrays`.

    * ``E`` (M, S, A, G1): mean over answered splits of realised target risk - alpha
      (``E^shift``, ``E^within``, ``E_g^LOCO``; Sec. 11.4); ``n_answered`` likewise.
    * ``cbar`` (M, S, A, G1): mean volume-weighted coverage (0 when nothing answered);
      ``fplus`` (M, S, A).
    * ``E_fixed`` (M, S, G1): mean of (realised risk at ``lambda_c``) - the arm's ``U_c`` (the
      fixed-coverage fallback; :func:`rgcal.shift.summarize_shift_splits` ``rule="fixed_coverage"``).
    * ``vfreq`` (M, S, A, G1): fraction of splits whose realised risk exceeds alpha.
    """
    al = np.asarray(arr.alphas)
    rc = arr.risk_cw
    viol = np.where(np.isnan(rc), False, rc > al[None, None, :, None])
    return {
        "E": _nanmean(rc) - al[None, None, :, None],
        "n_answered": (~np.isnan(rc)).sum(axis=0).astype(np.float64),
        "cbar": np.nan_to_num(arr.cov_cw, nan=0.0).mean(axis=0),
        "fplus": arr.certified.mean(axis=0),
        "vfreq": viol.mean(axis=0),
        "E_fixed": _nanmean(arr.fixed_risk_cw[:, None, :, :] - arr.fixed_ucb[..., None]),
        "fixed_ucb_mean": arr.fixed_ucb.mean(axis=0),
    }


def shift_split_table(arr: ShiftArrays) -> pd.DataFrame:
    """Tidy per-split table of a :class:`ShiftArrays` (``rule="ltt"`` rows, plus
    ``rule="fixed_coverage"`` rows when the fallback was computed)."""
    R, M, S, A = arr.thr.shape
    rows = []
    for r in range(R):
        for mi, arm in enumerate(arr.arms):
            for si, sig in enumerate(arr.signals):
                for ai, a in enumerate(arr.alphas):
                    for k, grp in enumerate(arr.groups):
                        rw = float(arr.risk_cw[r, mi, si, ai, k])
                        rows.append({"split": r, "arm": arm, "rule": "ltt", "signal": sig, "alpha": a, "group": grp,
                                     "threshold": arr.thr[r, mi, si, ai], "certified": bool(arr.certified[r, mi, si, ai]),
                                     "start_coverage": arr.start_cov[r, mi, ai], "n_cal_used": int(arr.n_units[r, mi]),
                                     "n_accepted": int(arr.n_acc[r, mi, si, ai, k]),
                                     "coverage_cw": float(arr.cov_cw[r, mi, si, ai, k]), "risk_cw": rw,
                                     "excess_cw": rw - a, "ucb": np.nan})
                if arr.fixed_coverage is not None:
                    for k, grp in enumerate(arr.groups):
                        rw = float(arr.fixed_risk_cw[r, si, k])
                        u = float(arr.fixed_ucb[r, mi, si])
                        rows.append({"split": r, "arm": arm, "rule": "fixed_coverage", "signal": sig, "alpha": np.nan,
                                     "group": grp, "threshold": arr.fixed_lam[r, si], "certified": np.nan,
                                     "start_coverage": arr.fixed_coverage, "n_cal_used": int(arr.n_units[r, mi]),
                                     "n_accepted": np.nan, "coverage_cw": float(arr.fixed_cov_cw[r, si, k]),
                                     "risk_cw": rw, "excess_cw": rw - u, "ucb": u})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- nested bootstrap


def _bootstrap_chunk(statistic: Callable[[Resample], Mapping[str, ArrayLike]], clusters: ArrayLike, seed: int,
                     replicates: Sequence[int]) -> list[dict[str, NDArray[np.float64]]]:
    """Replicates ``replicates`` of :func:`nested_bootstrap` (a worker's share)."""
    out = []
    for b in replicates:
        rs = resample_volumes(clusters, bootstrap_rng(seed, int(b)))
        out.append({k: np.asarray(v, dtype=np.float64) for k, v in statistic(rs).items()})
    return out


def nested_bootstrap(
    statistic: Callable[[Resample], Mapping[str, ArrayLike]],
    clusters: ArrayLike,
    *,
    B: int = 500,
    seed: int = PLAN_SEED,
    progress: Callable[[int, int], None] | None = None,
    workers: int = 1,
) -> dict[str, NDArray[np.float64]]:
    """Outer volume bootstrap of the nested design (Sec. 13).

    Replicate ``b`` resamples the volumes of ``clusters`` with
    ``rgcal.seeds.bootstrap_rng(seed, b)`` (:func:`analysis.stats.resample_volumes`) and calls
    ``statistic(resample)``, which runs its inner splits on the resample (``split_on =
    resample.orig``; ``clusters = resample.copy``). Returns each output stacked along a leading
    axis of length ``B``. ``workers > 1`` spreads the replicates over processes (``statistic``
    must then be picklable, e.g. a :func:`functools.partial` of a module-level function); every
    replicate has its own seed, so the result does not depend on ``workers``.
    """
    results: list[dict[str, NDArray[np.float64]]] = []
    if int(workers) <= 1:
        for b in range(int(B)):
            results.extend(_bootstrap_chunk(statistic, clusters, seed, [b]))
            if progress is not None:
                progress(b + 1, int(B))
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        chunks = [c for c in np.array_split(np.arange(int(B)), int(workers) * 4) if c.size]
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
            futures = [ex.submit(_bootstrap_chunk, statistic, clusters, seed, c.tolist()) for c in chunks]
            for fut in futures:
                results.extend(fut.result())
                if progress is not None:
                    progress(len(results), int(B))
    keys = list(results[0]) if results else []
    return {k: np.stack([r[k] for r in results]) for k in keys}
