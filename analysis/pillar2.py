"""Pillar 2: the selective guarantee (plan Sec. 10).

* :func:`make_population` - the analysis population of one run (rule-V ``volume_group`` as the
  exchangeable unit, group6 cells, confidences with forced abstentions at ``-inf``; Sec. 6.2, 10.2).
* :func:`run_primary` - the primary split study (Sec. 10.2-10.3, R = 200, ``floor(G_c / 2)``
  calibration volumes per cell, one item per calibration volume, fixed deployment grid started at
  ``j0``), at alpha 0.20 and the H3 fallback alphas 0.25 / 0.30, with ``U_c`` (Sec. 10.7), the
  frontier (Sec. 10.8a) and Mondrian (Sec. 11.3) on the same splits.
* Tables: :func:`endpoint_table` (C-bar, f+, risk, v-hat; Sec. 10.6), :func:`ucb_table` (Sec. 10.7),
  :func:`frontier_tables` (Sec. 10.8a), with nested-bootstrap CIs from :func:`pooled_bootstrap`.
* :func:`operating_point` (the H3 fallback, Sec. 10.9), :func:`h3` and :func:`h3b` (Sec. 10.9).
* :func:`weaker_guarantees` (Sec. 10.10, through :mod:`rgcal.weaker`), :func:`rgcal_default`
  (the Sec. 10.3 sensitivity analysis, through :func:`rgcal.evaluate.evaluate_splits`),
  :func:`secondary_grid` (Sec. 10.8) and :func:`signal_quality` (AUROC, AURC, E-AURC, Spearman;
  Sec. 10.8, 11.2).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats as sstats

from rgcal.clusters import cluster_weights, encode
from rgcal.evaluate import aurc, cluster_bootstrap, evaluate_splits, excess_aurc, risk_coverage_curve, summarize_splits
from rgcal.groups import GROUP6
from rgcal.ltt import coverage_grid, deployment_grid, ltt_certify
from rgcal.pvalues import clopper_pearson_upper
from rgcal.seeds import bootstrap_rng
from rgcal.weaker import evaluate_weaker_guarantees, summarize_weaker_guarantees

from .data import confidence, signal_available, subset_rows
from .engine import ALL, PooledArrays, nested_bootstrap, pooled_statistics, pooled_study
from .plan import (
    ALPHA,
    B_BOOT,
    B_H3B,
    B_OUTER,
    C10,
    CA_LEVEL,
    CI_LEVEL,
    CRC_ALPHAS,
    DELTA,
    FIXED_COVERAGE,
    FRONTIER_ALPHAS,
    H3_FALLBACK_ALPHAS,
    H3_MIN_COVERAGE,
    H3_VALID,
    H3_VIOLATED,
    H3B_SE_MULT,
    PLAN_SEED,
    R_INNER,
    R_SPLITS,
    SECONDARY_ALPHAS,
    SECONDARY_DELTAS,
    SECONDARY_TAUS,
    START_MULT,
    TAU,
    UCB_BONFERRONI,
)
from .stats import Resample, auroc, nanmean, percentile_ci

__all__ = [
    "Population",
    "make_population",
    "run_primary",
    "pooled_bootstrap",
    "endpoint_table",
    "cell_table",
    "ucb_table",
    "frontier_tables",
    "bound_split_tables",
    "operating_point",
    "h3_decision",
    "h3",
    "h3b",
    "h3b_decision",
    "weaker_guarantees",
    "rgcal_default",
    "secondary_grid",
    "signal_quality",
    "risk_coverage_curves",
]


# ------------------------------------------------------------------------------- population


@dataclass(eq=False)
class Population:
    """One analysis population: per-item arrays in the order of ``table``.

    ``cells`` is the order of first appearance of the group6 labels (rgcal's order, which fixes
    the Mondrian draws); reports sort cells by :data:`rgcal.groups.GROUP6`.
    """

    name: str
    table: pd.DataFrame
    conf: dict[str, NDArray[np.float64]]
    dice: NDArray[np.float64]
    clusters: NDArray[Any]
    groups: NDArray[np.object_]
    cells: list[str]

    @property
    def loss(self) -> NDArray[np.float64]:
        return (self.dice < TAU).astype(np.float64)

    @property
    def signals(self) -> list[str]:
        return list(self.conf)

    @property
    def n_volumes(self) -> int:
        return int(encode(self.clusters)[1].size)

    def take(self, signals: Sequence[str]) -> dict[str, NDArray[np.float64]]:
        return {s: self.conf[s] for s in signals if s in self.conf}


def make_population(table: pd.DataFrame, subset: str | None, signals: Sequence[str], *,
                    forced: bool = True, name: str | None = None) -> Population:
    """Rows of ``subset`` with the confidence of every available signal (unavailable signals,
    i.e. fewer than two distinct finite values, are left out)."""
    t = subset_rows(table, subset)
    conf = {s: confidence(t, s, forced=forced) for s in signals if signal_available(t, s)}
    g = t["group"].to_numpy(dtype=object)
    return Population(name=name or str(subset or "full"), table=t, conf=conf,
                      dice=t["dice"].to_numpy(dtype=float), clusters=t["cluster"].to_numpy(),
                      groups=g, cells=list(pd.unique(pd.Series(g))))


def _cell_order(cells: Sequence[str]) -> list[str]:
    rank = {c: i for i, c in enumerate(GROUP6)}
    return sorted(cells, key=lambda c: rank.get(c, len(rank)))


# ------------------------------------------------------------------------------- primary study


def run_primary(pop: Population, signals: Sequence[str] | None = None, *,
                alphas: Sequence[float] = (ALPHA, *H3_FALLBACK_ALPHAS), delta: float = DELTA,
                R: int = R_SPLITS, seed: int = PLAN_SEED, mondrian: bool = True, stratify: bool = True,
                tau: float = TAU) -> PooledArrays:
    """The plan's primary split study on ``pop`` for ``signals`` (default: all available)."""
    sig = pop.take(signals if signals is not None else pop.signals)
    return pooled_study(sig, pop.dice, pop.clusters, pop.groups, tau=tau, alphas=alphas, delta=delta, R=R,
                        seed=seed, mondrian=mondrian, stratify=stratify, cells=pop.cells)


def _pooled_replicate(rs: Resample, conf: Mapping[str, NDArray[np.float64]], dice: NDArray[np.float64],
                      groups: NDArray[np.object_], cells: list[str], alphas: tuple[float, ...], delta: float,
                      R_inner: int, seed: int, tau: float) -> dict[str, NDArray[np.float64]]:
    arr = pooled_study({k: v[rs.idx] for k, v in conf.items()}, dice[rs.idx], rs.copy, groups[rs.idx], tau=tau,
                       alphas=alphas, delta=delta, R=R_inner, seed=seed, cells=cells, split_on=rs.orig)
    return pooled_statistics(arr)


def pooled_bootstrap(pop: Population, signals: Sequence[str], *, alphas: Sequence[float] = (ALPHA,),
                     delta: float = DELTA, B: int = B_OUTER, R_inner: int = R_INNER, seed: int = PLAN_SEED,
                     tau: float = TAU, progress: Callable[[int, int], None] | None = None, workers: int = 1
                     ) -> dict[str, NDArray[np.float64]]:
    """Nested volume bootstrap (Sec. 13) of :func:`analysis.engine.pooled_statistics`: ``B`` outer
    volume resamples x ``R_inner`` splits drawn on the original volume IDs. Every output gains a
    leading axis of length ``B``; signal and alpha axes follow ``signals`` and ``alphas``."""
    stat = partial(_pooled_replicate, conf=pop.take(signals), dice=pop.dice, groups=pop.groups, cells=pop.cells,
                   alphas=tuple(float(a) for a in alphas), delta=float(delta), R_inner=int(R_inner), seed=int(seed),
                   tau=float(tau))
    return nested_bootstrap(stat, pop.clusters, B=B, seed=seed, progress=progress, workers=workers)


def _ci(boot: Mapping[str, NDArray[np.float64]] | None, key: str, index: tuple[Any, ...],
        level: float = CI_LEVEL) -> tuple[float, float]:
    if boot is None or key not in boot:
        return float("nan"), float("nan")
    lo, hi = percentile_ci(boot[key][(slice(None), *index)], level)
    return float(lo), float(hi)


def endpoint_table(arr: PooledArrays, boot: Mapping[str, NDArray[np.float64]] | None = None,
                   boot_signals: Sequence[str] | None = None, boot_alphas: Sequence[float] | None = None
                   ) -> pd.DataFrame:
    """Per signal and alpha: C-bar (mean certified coverage, volume-weighted), f+, mean realised
    risk over answering splits, v-hat (H3), mean certificate units and start coverage, mean
    ``U_{0.20}``, with nested-bootstrap 95% CIs where ``boot`` covers the cell (Sec. 10.6)."""
    st = pooled_statistics(arr)
    rows = []
    ci20 = list(arr.levels).index(FIXED_COVERAGE) if FIXED_COVERAGE in list(arr.levels) else None
    for si, sig in enumerate(arr.signals):
        for ai, a in enumerate(arr.alphas):
            row: dict[str, Any] = {
                "signal": sig, "alpha": a, "delta": arr.delta, "tau": arr.tau, "R": arr.R,
                "C_bar": float(st["cbar"][si, ai]), "f_plus": float(st["fplus"][si, ai]),
                "risk_answered_mean": float(st["risk_answered"][si, ai]), "v_hat": float(st["vhat"][si, ai]),
                "n_cal_used_mean": float(arr.n_units.mean()), "start_coverage": nanmean(arr.start_cov[:, ai]),
                "U_020_mean": float(st["ucb_mean"][si, ci20]) if ci20 is not None else np.nan,
            }
            bi = boot_signals.index(sig) if boot_signals and sig in boot_signals else None
            bj = list(boot_alphas).index(a) if boot_alphas and a in list(boot_alphas) else None
            if boot is not None and bi is not None and bj is not None:
                row["C_bar_ci_low"], row["C_bar_ci_high"] = _ci(boot, "cbar", (bi, bj))
                row["f_plus_ci_low"], row["f_plus_ci_high"] = _ci(boot, "fplus", (bi, bj))
            if boot is not None and bi is not None and ci20 is not None:
                row["U_020_ci_low"], row["U_020_ci_high"] = _ci(boot, "ucb_mean", (bi, ci20))
            rows.append(row)
    return pd.DataFrame(rows)


def cell_table(arr: PooledArrays) -> pd.DataFrame:
    """Per signal, alpha and cell: pooled coverage and realised risk (``E_g`` = mean risk - alpha
    over answering splits; Sec. 11.3) next to the Mondrian certificate's coverage, P_fire (the
    fraction of splits in which it certifies) and violation frequency, and the realised risk at
    the pooled fixed-coverage rule ``lambda_{0.20}`` minus the pooled ``U_{0.20}``."""
    st = pooled_statistics(arr)
    mon = arr.mondrian
    rows = []
    for si, sig in enumerate(arr.signals):
        for ai, a in enumerate(arr.alphas):
            for k, grp in enumerate(arr.groups):
                row: dict[str, Any] = {
                    "signal": sig, "alpha": a, "group": grp, "pooled_coverage_cw": float(st["cov_cw_mean"][si, ai, k]),
                    "pooled_E": float(st["E"][si, ai, k]), "pooled_n_answered": int(st["n_answered"][si, ai, k]),
                    "pooled_risk_answered": float(st["E"][si, ai, k] + a),
                    "fixed_E": float(st["E_fixed"][si, k]), "fixed_coverage_cw": float(st["fixed_cov_cw"][si, k]),
                    "n_test_items_mean": float(arr.n_test[:, k].mean()),
                    "n_test_volumes_mean": float(arr.n_test_volumes[:, k].mean()),
                }
                if mon is not None:
                    rc = mon["risk_cw"][:, si, ai, k]
                    row["mondrian_coverage_cw"] = float(np.nan_to_num(mon["cov_cw"][:, si, ai, k], nan=0.0).mean())
                    row["mondrian_violation_freq"] = float(np.where(np.isnan(rc), False, rc > a).mean())
                    row["mondrian_risk_answered"] = nanmean(rc)
                    if grp != ALL:
                        row["mondrian_P_fire"] = float(mon["certified"][:, si, ai, k].mean())
                        row["mondrian_n_cal_used_mean"] = float(mon["n_units"][:, k].mean())
                        row["mondrian_start_coverage"] = nanmean(mon["start_cov"][:, ai, k])
                rows.append(row)
    return pd.DataFrame(rows)


def ucb_table(arr: PooledArrays, boot: Mapping[str, NDArray[np.float64]] | None = None,
              boot_signals: Sequence[str] | None = None) -> pd.DataFrame:
    """Key secondary endpoint (Sec. 10.7): per signal and fixed coverage ``c``, the mean, median,
    5th and 95th percentile over splits of ``U_c`` (Clopper-Pearson at ``1 - delta / 10`` on the
    calibration error rate among answered units), the mean answered units, the realised deployment
    coverage and risk at ``lambda_c``, and the fraction of splits whose realised risk exceeds
    ``U_c`` (the H3 fallback). Nested-bootstrap CI of the mean ``U_c``."""
    st = pooled_statistics(arr)
    rows = []
    for si, sig in enumerate(arr.signals):
        for ci, c in enumerate(arr.levels):
            u = arr.ucb[:, si, ci]
            row = {"signal": sig, "coverage": float(c), "level": 1.0 - arr.ucb_delta, "U_mean": float(u.mean()),
                   "U_median": float(np.median(u)), "U_q05": float(np.quantile(u, 0.05)),
                   "U_q95": float(np.quantile(u, 0.95)), "n_answered_mean": float(arr.ucb_n[:, si, ci].mean()),
                   "cal_risk_mean": nanmean(np.where(arr.ucb_n[:, si, ci] > 0,
                                                     arr.ucb_k[:, si, ci] / np.maximum(arr.ucb_n[:, si, ci], 1), np.nan)),
                   "deployment_coverage_cw_mean": nanmean(arr.dep_cov_cw[:, si, ci]),
                   "deployment_risk_cw_mean": float(st["dep_risk_mean"][si, ci]),
                   "exceed_freq": float(st["ucb_exceed"][si, ci])}
            if boot is not None and boot_signals and sig in boot_signals:
                row["U_mean_ci_low"], row["U_mean_ci_high"] = _ci(boot, "ucb_mean", (boot_signals.index(sig), ci))
            rows.append(row)
    return pd.DataFrame(rows)


def frontier_tables(arr: PooledArrays, boot: Mapping[str, NDArray[np.float64]] | None = None,
                    boot_signals: Sequence[str] | None = None,
                    alphas: Sequence[float] = FRONTIER_ALPHAS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Certified-coverage frontier (Sec. 10.8a): ``(bounds, cstar)``.

    ``bounds``: per signal, tau and ``c``: mean and median of ``U(tau, c)`` (simultaneous, each at
    ``1 - delta / 40``). ``cstar``: per signal, tau and alpha: mean over splits of
    ``c*(tau, alpha) = max{c in C10 : U(tau, c) <= alpha}`` (0 if none) and P(c* > 0); nested
    bootstrap CIs where available."""
    st = pooled_statistics(arr, alphas)
    b_rows, c_rows = [], []
    for si, sig in enumerate(arr.signals):
        bi = boot_signals.index(sig) if boot_signals and sig in boot_signals else None
        for ti, t in enumerate(arr.frontier_taus):
            for ci, c in enumerate(arr.levels):
                u = arr.fr_ucb[:, si, ti, ci]
                row = {"signal": sig, "tau": t, "coverage": float(c), "level": 1.0 - arr.frontier_delta,
                       "U_mean": float(u.mean()), "U_median": float(np.median(u))}
                if boot is not None and bi is not None:
                    row["U_mean_ci_low"], row["U_mean_ci_high"] = _ci(boot, "fr_ucb_mean", (bi, ti, ci))
                b_rows.append(row)
            for ai, a in enumerate(alphas):
                row = {"signal": sig, "tau": t, "alpha": float(a), "cstar_mean": float(st["cstar_mean"][si, ti, ai]),
                       "cstar_pos": float(st["cstar_pos"][si, ti, ai])}
                if boot is not None and bi is not None and boot["cstar_mean"].shape[-1] == len(alphas):
                    row["cstar_ci_low"], row["cstar_ci_high"] = _ci(boot, "cstar_mean", (bi, ti, ai))
                c_rows.append(row)
    return pd.DataFrame(b_rows), pd.DataFrame(c_rows)


def bound_split_tables(arr: PooledArrays) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-split ``U_c`` (Sec. 10.7) and frontier ``U(tau, c)`` / ``c*`` inputs (Sec. 10.8a:
    "reported per split"): ``(ucb_splits, frontier_splits)``."""
    R, S, C = arr.ucb.shape
    r, si, ci = np.meshgrid(np.arange(R), np.arange(S), np.arange(C), indexing="ij")
    sig = np.asarray(arr.signals, dtype=object)
    u = pd.DataFrame({"split": r.ravel(), "signal": sig[si.ravel()], "coverage": arr.levels[ci.ravel()],
                      "threshold": arr.ucb_lam.ravel(), "n_answered": arr.ucb_n.ravel(), "errors": arr.ucb_k.ravel(),
                      "U": arr.ucb.ravel(), "level": 1.0 - arr.ucb_delta,
                      "deployment_coverage_cw": arr.dep_cov_cw.ravel(), "deployment_risk_cw": arr.dep_risk_cw.ravel()})
    T = len(arr.frontier_taus)
    r, si, ti, ci = np.meshgrid(np.arange(R), np.arange(S), np.arange(T), np.arange(C), indexing="ij")
    f = pd.DataFrame({"split": r.ravel(), "signal": sig[si.ravel()],
                      "tau": np.asarray(arr.frontier_taus, dtype=float)[ti.ravel()] if T else np.zeros(0),
                      "coverage": arr.levels[ci.ravel()], "n_answered": arr.ucb_n[r.ravel(), si.ravel(), ci.ravel()],
                      "errors": arr.fr_k.ravel(), "U": arr.fr_ucb.ravel(), "level": 1.0 - arr.frontier_delta})
    return u, f


# ------------------------------------------------------------------------------------- H3


def operating_point(cbar_by_alpha: Mapping[float, float], *, primary: float = ALPHA,
                    fallbacks: Sequence[float] = H3_FALLBACK_ALPHAS, min_coverage: float = H3_MIN_COVERAGE
                    ) -> dict[str, Any]:
    """The H3 operating point (Sec. 10.9), also used by H5, H6 and H6c (Sec. 11.3-11.4).

    The primary alpha if its C-bar is >= 0.05; otherwise the smallest fallback alpha (0.25, 0.30)
    whose C-bar is >= 0.05; otherwise the fixed coverage 0.20 (``kind="fixed_coverage"``).
    """
    for a in (primary, *fallbacks):
        c = cbar_by_alpha.get(float(a), float("nan"))
        if np.isfinite(c) and c >= min_coverage:
            return {"kind": "ltt", "alpha": float(a), "coverage": None, "cbar": float(c)}
    return {"kind": "fixed_coverage", "alpha": None, "coverage": FIXED_COVERAGE, "cbar": None}


def h3_decision(v_hat: float, mean_risk: float, alpha: float) -> str:
    """Sec. 10.9: ``"valid"`` if v-hat <= 0.180; ``"violated"`` if v-hat > 0.215 and the mean
    realised risk over splits exceeds alpha; otherwise ``"inconclusive"``."""
    if v_hat <= H3_VALID:
        return "valid"
    if v_hat > H3_VIOLATED and np.isfinite(mean_risk) and mean_risk > alpha:
        return "violated"
    return "inconclusive"


def h3(arr: PooledArrays, op: Mapping[str, Any], signal: str = "S_agree") -> dict[str, Any]:
    """H3 at the operating point ``op`` (:func:`operating_point`).

    LTT operating point: v-hat = fraction of the R splits whose realised (volume-weighted)
    selective risk exceeds alpha, and the mean realised risk over answering splits. Fixed-coverage
    fallback: per level ``c`` of ``C10``, the fraction of splits whose realised risk at
    ``lambda_c`` exceeds ``U_c``, against ``delta / 10 + 0.05``; ``"valid"`` when no level exceeds
    it, else ``"exceeds_reference"`` (``docs/amendments_pending/analysis.md``).
    """
    st = pooled_statistics(arr)
    si = arr.signals.index(signal)
    if op["kind"] == "ltt":
        ai = arr.alphas.index(float(op["alpha"]))
        v, rk = float(st["vhat"][si, ai]), float(st["risk_answered"][si, ai])
        return {"operating_point": dict(op), "signal": signal, "v_hat": v, "mean_risk_answered": rk,
                "alpha": float(op["alpha"]), "R": arr.R, "decision": h3_decision(v, rk, float(op["alpha"])),
                "thresholds": {"valid": H3_VALID, "violated": H3_VIOLATED}}
    ref = arr.ucb_delta + 0.05
    exceed = {float(c): float(st["ucb_exceed"][si, ci]) for ci, c in enumerate(arr.levels)}
    ok = all(v <= ref for v in exceed.values())
    return {"operating_point": dict(op), "signal": signal, "exceed_freq_by_coverage": exceed, "reference": ref,
            "R": arr.R, "decision": "valid" if ok else "exceeds_reference"}


def h3b(conf: NDArray[np.float64], loss: NDArray[np.float64], clusters: NDArray[Any], *, n_cal: int,
        alpha: float | None = ALPHA, delta: float = DELTA, B: int = B_H3B, seed: int = PLAN_SEED,
        coverages: Sequence[float] = C10, start_mult: float = START_MULT) -> pd.DataFrame:
    """H3b volume-bootstrap experiment (Sec. 10.9).

    The population is the empirical one (a volume uniformly, then an item uniformly within it), so
    the true selective risk of any threshold is exact. Each of ``B`` draws (draw ``b`` uses
    ``bootstrap_rng(seed, b)``) takes ``n_cal`` volumes with replacement and certifies with
    (i) ``one_per_volume`` (one uniform item per drawn volume; the plan's unit) and
    (ii) ``all_items_iid`` (every item of the drawn volumes treated as independent).

    ``alpha`` given (LTT operating point): the plan's procedure on the population's fixed grid
    (volume-weighted coverage quantiles, started at ``j0`` from ``n_cal``, the same grid for both
    arms); a violation is a certified threshold whose true risk exceeds alpha. A third arm,
    ``all_items_iid_own_start`` (sensitivity, not used by :func:`h3b_decision`), is arm (ii) with
    ``j0`` computed from its own item count, as an analyst who ignores clustering would start it
    (``docs/amendments_pending/analysis.md``). ``alpha=None`` (fixed-coverage operating point):
    ``U_c`` at ``1 - delta / 10`` on the population's ``lambda_c`` for every ``c``; a violation is
    any level whose true risk exceeds its bound (simultaneous at ``delta``).

    Returns one row per arm with the violation rate, its Monte-Carlo SE, the software-check bound
    ``delta + 3 sqrt(delta (1 - delta) / B)``, whether the rate is within it and the mean start
    coverage ``c_{j0}``.
    """
    s = np.asarray(conf, dtype=np.float64)
    e = np.asarray(loss, dtype=np.float64)
    codes, uniq = encode(clusters)
    n_vol = uniq.size
    w = cluster_weights(clusters)
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes, minlength=n_vol)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))

    def true_risk(thr: float) -> tuple[float, float]:
        if not np.isfinite(thr):
            return 0.0, float("nan")
        acc = s >= thr
        wa = float(w[acc].sum())
        return wa / float(w.sum()), (float((w * e)[acc].sum()) / wa if wa > 0 else float("nan"))

    grids: dict[int, tuple[NDArray[np.float64], int | None]] = {}

    def grid_for(n: int) -> tuple[NDArray[np.float64], int | None]:
        if n not in grids:
            assert alpha is not None
            grids[n] = deployment_grid(s, int(n), float(alpha), delta, weights=w, mult=start_mult)
        return grids[n]

    if alpha is not None:
        grid, j0 = grid_for(int(n_cal))
        lam_c = true_c = None
    else:
        grid, j0 = np.zeros(0), None
        lam_c = coverage_grid(s, coverages, w)
        true_c = np.array([true_risk(x)[1] for x in lam_c])
    level = float(delta) / UCB_BONFERRONI
    rows: list[dict[str, Any]] = []
    for b in range(int(B)):
        rng = bootstrap_rng(seed, b)
        vols = rng.integers(0, n_vol, size=int(n_cal))
        one = order[starts[vols] + np.floor(rng.random(vols.size) * sizes[vols]).astype(np.int64)]
        every = np.concatenate([order[starts[v]:starts[v] + sizes[v]] for v in vols])
        arms = [("one_per_volume", one, grid, j0), ("all_items_iid", every, grid, j0)]
        if alpha is not None:
            arms.append(("all_items_iid_own_start", every, *grid_for(int(every.size))))
        for arm, idx, g_arm, j_arm in arms:
            if alpha is not None:
                cert = ltt_certify(s[idx], e[idx], float(alpha), delta, grid=g_arm, start="top", min_accept=1)
                thr = float("nan") if cert.threshold is None else float(cert.threshold)
                cov, risk = true_risk(thr)
                viol = bool(np.isfinite(thr) and risk > float(alpha))
                rows.append({"arm": arm, "b": b, "certified": cert.certified, "true_coverage": cov,
                             "true_risk": risk, "violation": viol,
                             "start_coverage": np.nan if j_arm is None else float((j_arm + 1) / 100)})
            else:
                assert lam_c is not None and true_c is not None
                safe = np.where(np.isnan(lam_c), np.inf, lam_c)
                n_c = (s[idx][:, None] >= safe[None, :]).sum(axis=0)
                k_c = ((s[idx][:, None] >= safe[None, :]) & (e[idx][:, None] == 1)).sum(axis=0)
                u = clopper_pearson_upper(k_c, n_c, level)
                viol = bool(np.any(np.where(np.isnan(true_c), False, true_c > u)))
                rows.append({"arm": arm, "b": b, "certified": True, "true_coverage": np.nan, "true_risk": np.nan,
                             "violation": viol, "start_coverage": np.nan})
    df = pd.DataFrame(rows)
    out = df.groupby("arm", sort=False).agg(
        B=("b", "size"), certified_frac=("certified", "mean"), true_coverage_mean=("true_coverage", "mean"),
        true_risk_mean=("true_risk", "mean"), violation_rate=("violation", "mean"),
        start_coverage=("start_coverage", "mean")).reset_index()
    out["violation_mc_se"] = np.sqrt(out["violation_rate"] * (1 - out["violation_rate"]) / out["B"])
    out["bound"] = float(delta) + H3B_SE_MULT * math.sqrt(float(delta) * (1 - float(delta)) / int(B))
    out["within_bound"] = out["violation_rate"] <= out["bound"]
    out["n_cal"], out["n_volumes"] = int(n_cal), int(n_vol)
    out["mode"] = "ltt" if alpha is not None else "fixed_coverage_ucb"
    out["alpha"] = np.nan if alpha is None else float(alpha)
    out["used_for_decision"] = out["arm"].isin(["one_per_volume", "all_items_iid"])
    return out


def h3b_decision(table: pd.DataFrame) -> dict[str, Any]:
    """H3b decisions (Sec. 10.9): the software check on arm (i) (``"pass"`` if its violation rate
    is within ``delta + 3 SE``, else ``"stop_and_investigate"``) and, for arm (ii), "ignoring
    clustering inflates violations" ``"supported"`` if its rate exceeds the same bound."""
    t = table.set_index("arm")
    one, every = t.loc["one_per_volume"], t.loc["all_items_iid"]
    inflates = "supported" if float(every["violation_rate"]) > float(one["bound"]) else "not_supported"
    out = {"decision": inflates, "software_check": "pass" if bool(one["within_bound"]) else "stop_and_investigate",
           "one_per_volume_violation_rate": float(one["violation_rate"]),
           "all_items_iid_violation_rate": float(every["violation_rate"]), "bound": float(one["bound"]),
           "ignoring_clustering_inflates": inflates}
    if "all_items_iid_own_start" in t.index:  # sensitivity: arm (ii) started at its own item count
        own = t.loc["all_items_iid_own_start"]
        out["sensitivity_own_start"] = {
            "violation_rate": float(own["violation_rate"]), "start_coverage_mean": float(own["start_coverage"]),
            "ignoring_clustering_inflates": "supported" if float(own["violation_rate"]) > float(one["bound"])
            else "not_supported"}
    return out


# ------------------------------------------------------------------- other guarantees, sensitivities


def weaker_guarantees(pop: Population, signals: Sequence[str], *, R: int = R_SPLITS, seed: int = PLAN_SEED,
                      tau: float = TAU) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CRC joint risk (alpha_J 0.05, 0.10) and Conformal Alignment FDR (0.20) per split
    (Sec. 10.10) on the primary splits and calibration units (``rounding="floor"``), through
    :func:`rgcal.weaker.evaluate_weaker_guarantees`; returns ``(per_split, summary)``."""
    frames = []
    err = (pop.dice < tau).astype(float)
    for s in signals:
        if s not in pop.conf:
            continue
        df = evaluate_weaker_guarantees(pop.conf[s], err, pop.clusters, pop.groups, crc_alphas=CRC_ALPHAS,
                                        ca_level=CA_LEVEL, R=R, seed=seed, rounding="floor")
        frames.append(df.assign(signal=s, population=pop.name, tau=float(tau)))
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    per = pd.concat(frames, ignore_index=True)
    return per, summarize_weaker_guarantees(per, by=["population", "signal", "tau", "method", "level"])


def rgcal_default(pop: Population, signals: Sequence[str], *, alpha: float = ALPHA, delta: float = DELTA,
                  R: int = R_SPLITS, seed: int = PLAN_SEED, tau: float = TAU) -> pd.DataFrame:
    """The Sec. 10.3 sensitivity analysis: rgcal's default certificate (data-dependent grid,
    ``start="first_testable"``, ``min_accept = ceil(0.10 n_cal)``), valid under the monotone
    selective-risk assumption, on the primary splits. Summary rows of
    :func:`rgcal.evaluate.summarize_splits` (pooled, ``ALL`` and per cell)."""
    frames = []
    err = (pop.dice < tau).astype(float)
    for s in signals:
        if s not in pop.conf:
            continue
        df = evaluate_splits(pop.conf[s], err, pop.clusters, pop.groups, alpha=alpha, delta=delta, R=R,
                             mode="one_per_cluster", scheme="pooled", seed=seed, grid="calibration",
                             min_accept_frac=0.1, rounding="floor")
        frames.append(summarize_splits(df).assign(signal=s, population=pop.name,
                                                  assumption="monotone selective risk"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def secondary_grid(pop: Population, signals: Sequence[str], *, taus: Sequence[float] = SECONDARY_TAUS,
                   alphas: Sequence[float] = SECONDARY_ALPHAS, deltas: Sequence[float] = SECONDARY_DELTAS,
                   R: int = R_SPLITS, seed: int = PLAN_SEED) -> pd.DataFrame:
    """Secondary grid (Sec. 10.8): every (tau, alpha, delta), each certificate individually valid
    at its delta; descriptive. Rows of :func:`endpoint_table` with ``population``."""
    frames = []
    sig = pop.take(signals)
    if not sig:
        return pd.DataFrame()
    for t in taus:
        for d in deltas:
            arr = pooled_study(sig, pop.dice, pop.clusters, pop.groups, tau=t, alphas=alphas, delta=d, R=R, seed=seed,
                               cells=pop.cells, frontier_taus=())
            frames.append(endpoint_table(arr).assign(population=pop.name))
    return pd.concat(frames, ignore_index=True)


def _quality_stat(conf: NDArray[np.float64], dice: NDArray[np.float64], tau: float,
                  refs: tuple[int, ...] = (0,)) -> NDArray[np.float64]:
    """Per signal (columns of ``conf``): AUROC (correct vs error at tau), AURC and E-AURC with the
    0/1 loss, AURC with ``1 - Dice``, Spearman(confidence, Dice); then the differences to each
    reference column in ``refs`` (one block per reference)."""
    err = (dice < tau).astype(float)
    cont = np.clip(1.0 - dice, 0.0, 1.0)
    vals = []
    for j in range(conf.shape[1]):
        c = conf[:, j]
        finite = np.where(np.isneginf(c), np.nan, c)
        ranked = np.where(np.isneginf(c), (np.nanmin(finite) - 1.0) if np.isfinite(finite).any() else 0.0, c)
        rho = float(sstats.spearmanr(ranked, dice).statistic) if np.unique(ranked).size > 1 else float("nan")
        vals.append([auroc(c, ~err.astype(bool)), aurc(c, err), excess_aurc(c, err), aurc(c, cont), rho])
    v = np.asarray(vals, dtype=np.float64)
    return np.concatenate([v.ravel(), *[(v - v[r]).ravel() for r in refs]])


QUALITY_METRICS: tuple[str, ...] = ("auroc", "aurc", "e_aurc", "aurc_1_minus_dice", "spearman")


#: Extra reference signals of the paired differences (Sec. 11.2 secondary: "S_sdc and S_pace vs
#: S_ent included"); the first signal (S_agree) is always a reference.
QUALITY_EXTRA_REFS: tuple[str, ...] = ("S_ent",)


def signal_quality(pop: Population, signals: Sequence[str], *, B: int = B_BOOT, seed: int = PLAN_SEED,
                   tau: float = TAU, extra_refs: Sequence[str] = QUALITY_EXTRA_REFS) -> pd.DataFrame:
    """Per signal: AUROC, AURC, E-AURC (Zenk et al.'s protocol; rgcal's ``aurc`` with expected
    tie-breaking), AURC with ``1 - Dice`` and Spearman with Dice, with paired 95% cluster-bootstrap
    CIs (B = 2,000, volume groups; Sec. 10.8, 11.2) and the paired difference (signal - reference)
    to the first signal (S_agree; columns ``ref_signal``, ``diff_vs_ref``, ``diff_ci_*``) and to
    each available signal of ``extra_refs`` (columns ``diff_vs_<ref>``, ``diff_vs_<ref>_ci_low``,
    ``diff_vs_<ref>_ci_high``; Sec. 11.2 asks for S_sdc and S_pace vs S_ent). All differences come
    from the same bootstrap replicates."""
    names = [s for s in signals if s in pop.conf]
    if not names:
        return pd.DataFrame()
    extra = [r for r in dict.fromkeys(extra_refs) if r in names and r != names[0]]
    refs = (0, *[names.index(r) for r in extra])
    mat = np.column_stack([pop.conf[s] for s in names])
    stat = partial(_quality_stat, tau=float(tau), refs=refs)
    bs = cluster_bootstrap(stat, pop.clusters, mat, pop.dice, n_boot=int(B), seed=int(seed))
    K, M = len(names), len(QUALITY_METRICS)
    rows = []
    for j, s in enumerate(names):
        for m, metric in enumerate(QUALITY_METRICS):
            i, i_d = j * M + m, K * M + j * M + m
            row = {"population": pop.name, "signal": s, "metric": metric, "estimate": float(bs.estimate[i]),
                   "ci_low": float(bs.lower[i]), "ci_high": float(bs.upper[i]), "ref_signal": names[0],
                   "diff_vs_ref": float(bs.estimate[i_d]), "diff_ci_low": float(bs.lower[i_d]),
                   "diff_ci_high": float(bs.upper[i_d])}
            for q, ref in enumerate(extra, start=1):
                i_q = (1 + q) * K * M + j * M + m
                row[f"diff_vs_{ref}"] = float(bs.estimate[i_q])
                row[f"diff_vs_{ref}_ci_low"] = float(bs.lower[i_q])
                row[f"diff_vs_{ref}_ci_high"] = float(bs.upper[i_q])
            rows.append(row)
    return pd.DataFrame(rows)


def risk_coverage_curves(pop: Population, signals: Sequence[str], tau: float = TAU) -> pd.DataFrame:
    """Pooled risk-coverage curves per signal, with the 0/1 loss and with ``1 - Dice`` (Sec. 10.8)."""
    frames = []
    err = (pop.dice < tau).astype(float)
    cont = np.clip(1.0 - pop.dice, 0.0, 1.0)
    for s in signals:
        if s not in pop.conf:
            continue
        for loss_name, loss in (("binary", err), ("one_minus_dice", cont)):
            frames.append(risk_coverage_curve(pop.conf[s], loss).assign(signal=s, loss=loss_name,
                                                                         population=pop.name))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
