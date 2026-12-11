"""Evaluation: repeated volume-disjoint splits, risk-coverage curves, AURC,
cluster bootstrap and cross-group shift.

Definitions used throughout (one row per split and group):

* ``coverage``: fraction of held-out test items answered (0 when the rule is
  uncertifiable, so the mean over splits is the *certified coverage*).
* ``risk``: realised selective risk, the mean loss among answered test items
  (NaN when nothing is answered).
* ``violation``: ``risk > alpha`` on the test half. Note that this is a
  finite-test-set quantity; even an exactly valid certificate (true risk
  ``<= alpha``) shows some realised violations from test-set noise. The
  *violation frequency* is the mean of ``violation`` over splits.
* ``*_cw`` columns: the same with every test cluster (volume) weighted
  equally, which is the law that the ``one_per_cluster`` guarantee refers to.
* ``cluster_valid``: True when the certificate accounts for clustering
  (``mode="one_per_cluster"``, or every cluster has one item). Rows with
  ``cluster_valid = False`` are the naive item-mode comparison; never base a
  per-group or pooled claim on them.

Reading the violation frequency on real data
--------------------------------------------
The ``R`` splits are re-splits of **one** fixed dataset. They overlap
heavily, and each test half adds its own noise, so the violation frequency
over splits is *not* an estimate of ``P(R(lam_hat) > alpha)``, the quantity
``delta`` bounds. Across independent datasets it varies widely around that
probability, and ``violation_mc_se`` (in :func:`summarize_splits`) is only the
Monte-Carlo error of averaging over splits of this dataset. Do not test
validity on U-MRG by comparing the violation frequency with ``delta``.
Validity is shown on synthetic data with a known true risk
(``tests/test_rgcal_validity.py``). On real data, report the distribution of
test-half risk and coverage.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from .calibration import Mode, calibrate, group_names, mondrian_calibrate, per_group_report
from .clusters import Rounding, SeedLike, as_rng, cluster_split, cluster_weights, encode
from .ltt import PLAN_START_MULT, SelectiveCertificate, _as_coverages, deployment_grid
from .seeds import PLAN_SEED, bootstrap_rng, split_rng

__all__ = [
    "Scheme",
    "GridKind",
    "grid_kind",
    "selective_risk",
    "risk_coverage_curve",
    "aurc",
    "excess_aurc",
    "BootstrapResult",
    "cluster_bootstrap",
    "evaluate_splits",
    "summarize_splits",
    "cross_group_shift",
    "leave_one_group_out",
]

Scheme = Literal["pooled", "mondrian", "mondrian_bonferroni"]
GridKind = Literal["calibration", "deployment"]


# ------------------------------------------------------------- basic quantities


def selective_risk(
    scores: ArrayLike,
    losses: ArrayLike,
    threshold: float | None,
    weights: ArrayLike | None = None,
) -> tuple[float, float, int]:
    """``(coverage, risk, n_accepted)`` of the rule ``s >= threshold``.

    ``threshold=None`` accepts nothing (coverage 0, risk NaN). Optional
    ``weights`` (e.g. :func:`rgcal.clusters.cluster_weights`) weight both.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    loss = np.asarray(losses, dtype=np.float64).reshape(-1)
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    acc = np.zeros(s.size, dtype=bool) if threshold is None else s >= threshold
    n_acc = int(acc.sum())
    if s.size == 0:
        return float("nan"), float("nan"), 0
    wa = float(w[acc].sum())
    cov = wa / float(w.sum())
    risk = float((w * loss)[acc].sum() / wa) if wa > 0 else float("nan")
    return cov, risk, n_acc


def risk_coverage_curve(scores: ArrayLike, losses: ArrayLike) -> pd.DataFrame:
    """Selective risk at every distinct threshold, most selective first.

    Columns ``threshold, n_accepted, coverage, risk``; row ``j`` is the rule
    ``s >= threshold_j``. Tied scores enter together.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    loss = np.asarray(losses, dtype=np.float64).reshape(-1)
    if s.size == 0:
        return pd.DataFrame(columns=["threshold", "n_accepted", "coverage", "risk"])
    order = np.argsort(-s, kind="stable")
    ss = s[order]
    cum = np.cumsum(loss[order])
    # last index of each tie block in descending order
    is_last = np.ones(ss.size, dtype=bool)
    is_last[:-1] = ss[1:] != ss[:-1]
    ends = np.flatnonzero(is_last)
    n_acc = ends + 1
    return pd.DataFrame(
        {
            "threshold": ss[ends],
            "n_accepted": n_acc,
            "coverage": n_acc / s.size,
            "risk": cum[ends] / n_acc,
        }
    )


def _expected_cum_risk(scores: NDArray[np.float64], losses: NDArray[np.float64]) -> NDArray[np.float64]:
    """Selective risk at coverage k/n, k = 1..n, averaged over random tie-breaking."""
    order = np.argsort(-scores, kind="stable")
    ss = scores[order]
    ll = losses[order]
    n = ss.size
    new_block = np.ones(n, dtype=bool)
    new_block[1:] = ss[1:] != ss[:-1]
    block_id = np.cumsum(new_block) - 1
    starts = np.flatnonzero(new_block)
    sizes = np.diff(np.append(starts, n))
    block_mean = np.add.reduceat(ll, starts) / sizes
    cum_before = np.concatenate(([0.0], np.cumsum(ll)))[starts]  # loss sum before each block
    k = np.arange(1, n + 1)
    expected_cum = cum_before[block_id] + (k - starts[block_id]) * block_mean[block_id]
    return expected_cum / k


def aurc(scores: ArrayLike, losses: ArrayLike) -> float:
    """Area under the risk-coverage curve, ``(1/n) sum_k risk(k/n)``.

    As in Geifman, Uziel & El-Yaniv (ICLR 2019). Ties in the score are resolved
    by the expectation over random tie-breaking, so a constant score gives
    exactly the marginal risk. Lower is better.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    loss = np.asarray(losses, dtype=np.float64).reshape(-1)
    if s.size == 0:
        return float("nan")
    return float(_expected_cum_risk(s, loss).mean())


def excess_aurc(scores: ArrayLike, losses: ArrayLike) -> float:
    """AURC minus the AURC of the oracle ranking (losses ascending)."""
    loss = np.asarray(losses, dtype=np.float64).reshape(-1)
    if loss.size == 0:
        return float("nan")
    oracle = np.cumsum(np.sort(loss)) / np.arange(1, loss.size + 1)
    return aurc(scores, losses) - float(oracle.mean())


# ------------------------------------------------------------- cluster bootstrap


@dataclass(frozen=True, eq=False)
class BootstrapResult:
    """Percentile cluster-bootstrap confidence interval(s)."""

    estimate: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    replicates: NDArray[np.float64]
    level: float

    def as_frame(self, names: Sequence[str] | None = None) -> pd.DataFrame:
        k = self.estimate.size
        return pd.DataFrame(
            {
                "name": list(names) if names is not None else list(range(k)),
                "estimate": self.estimate,
                "ci_low": self.lower,
                "ci_high": self.upper,
            }
        )


def cluster_bootstrap(
    statistic: Callable[..., float | ArrayLike],
    clusters: ArrayLike,
    *arrays: ArrayLike,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: SeedLike = PLAN_SEED,
) -> BootstrapResult:
    """Cluster (volume) bootstrap: resample whole clusters with replacement.

    ``statistic(*arrays_subset)`` may return a scalar or a 1-D vector (for
    example the AURC of several signals, so that paired differences are
    resampled jointly). Replicates that return NaN are ignored in the
    percentile interval.

    Seeding (analysis plan, Sec. 5): an integer ``seed`` gives replicate ``b``
    its own generator ``default_rng(seed + 10_000 + b)``
    (:func:`rgcal.seeds.bootstrap_rng`), disjoint from the split streams
    ``default_rng(seed + r)``. A ``Generator``, a sequence of ints or ``None``
    is used as one sequential stream instead.
    """
    arrs = [np.asarray(a) for a in arrays]
    codes, uniq = encode(clusters)
    n = codes.size
    if any(a.shape[0] != n for a in arrs):
        raise ValueError("every array must have one row per item")
    est = np.atleast_1d(np.asarray(statistic(*arrs), dtype=np.float64))
    n_cl = uniq.size
    per_replicate = isinstance(seed, (int, np.integer)) and not isinstance(seed, bool)
    stream = None if per_replicate else as_rng(seed)
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes, minlength=n_cl)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    reps = np.empty((n_boot, est.size), dtype=np.float64)
    for b in range(n_boot):
        rng = bootstrap_rng(int(seed), b) if stream is None else stream  # type: ignore[arg-type]
        pick = rng.integers(0, n_cl, size=n_cl)
        sz = sizes[pick]
        offsets = np.arange(int(sz.sum())) - np.repeat(np.cumsum(sz) - sz, sz)
        idx = order[np.repeat(starts[pick], sz) + offsets]
        reps[b] = np.atleast_1d(np.asarray(statistic(*[a[idx] for a in arrs]), dtype=np.float64))
    tail = (1.0 - level) / 2.0
    with np.errstate(all="ignore"):
        lo = np.nanquantile(reps, tail, axis=0)
        hi = np.nanquantile(reps, 1.0 - tail, axis=0)
    return BootstrapResult(est, lo, hi, reps, level)


# --------------------------------------------------------- repeated split study


def _thr(threshold: float | None) -> float:
    """Threshold for a report column: NaN when uncertifiable, so that the
    ``threshold`` column exists in every split (also when none certifies)."""
    return float("nan") if threshold is None else float(threshold)


def _cluster_valid(clusters: NDArray[Any], mode: str) -> bool:
    """True when certificates in ``mode`` account for clustering: always for
    ``one_per_cluster``; for ``item`` only when every cluster has one item."""
    if mode == "one_per_cluster":
        return True
    codes, uniq = encode(clusters)
    return bool(np.bincount(codes, minlength=uniq.size).max(initial=0) <= 1)


def _prep(
    scores: ArrayLike, losses: ArrayLike, clusters: ArrayLike, groups: ArrayLike | None
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[Any], NDArray[np.object_] | None]:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    loss = np.asarray(losses, dtype=np.float64).reshape(-1)
    cl = np.asarray(clusters).reshape(-1)
    g = None if groups is None else np.asarray(groups, dtype=object).reshape(-1)
    if s.size != loss.size or s.size != cl.size or (g is not None and g.size != s.size):
        raise ValueError("scores, losses, clusters (and groups) must have the same length")
    return s, loss, cl, g


#: LTT arguments that ``grid="deployment"`` fixes (analysis plan, Sec. 10.3, item 5).
_DEPLOYMENT_FIXED: dict[str, Any] = {"start": "top", "min_accept": 1, "min_accept_frac": 0.0}


def grid_kind(grid: GridKind | ArrayLike) -> str:
    """``"calibration"``, ``"deployment"``, or ``"fixed"`` for an explicit array
    of thresholds (the value of the ``grid`` column in split tables)."""
    if isinstance(grid, str):
        if grid not in ("calibration", "deployment"):
            raise ValueError(f"unknown grid {grid!r} (use 'calibration', 'deployment' or an array)")
        return grid
    return "fixed"


def _ltt_args(grid: GridKind | ArrayLike, ltt_kwargs: dict[str, Any]) -> dict[str, Any]:
    """LTT keyword arguments for one ``grid``. An array is passed on as a fixed
    grid. ``"deployment"`` builds the grid per split and fixes
    ``start="top"``, ``min_accept=1`` and ``min_accept_frac=0``; passing a
    different value for any of them is an error."""
    kind = grid_kind(grid)
    if kind == "fixed":
        return {**ltt_kwargs, "grid": np.asarray(grid, dtype=np.float64).reshape(-1)}
    if kind == "calibration":
        return dict(ltt_kwargs)
    for key, value in _DEPLOYMENT_FIXED.items():
        if key in ltt_kwargs and ltt_kwargs[key] != value:
            raise ValueError(f"grid='deployment' uses {key}={value!r} (analysis plan, Sec. 10.3); "
                             f"got {ltt_kwargs[key]!r}")
    return {**ltt_kwargs, **_DEPLOYMENT_FIXED}


def _n_units(clusters: NDArray[Any], mode: str) -> int:
    """Calibration units of a calibration subset: volumes for
    ``one_per_cluster``, items for ``item``."""
    return int(encode(clusters)[1].size) if mode == "one_per_cluster" else int(clusters.size)


def _n_clusters(clusters: NDArray[Any]) -> int:
    """Number of distinct clusters (volumes) in a subset."""
    return int(encode(clusters)[1].size)


def _split_labels(clusters: NDArray[Any], split_on: ArrayLike | None) -> NDArray[Any]:
    """Labels on which the volume-disjoint split is drawn: ``clusters``, or
    ``split_on`` (for the nested bootstrap of the analysis plan, Sec. 13:
    the original volume of each resampled copy, so that all copies of a
    volume land on the same side). Every cluster must lie within one
    ``split_on`` unit."""
    if split_on is None:
        return clusters
    lab = np.asarray(split_on).reshape(-1)
    if lab.size != clusters.size:
        raise ValueError("split_on must have one label per item")
    c_codes, _ = encode(clusters)
    l_codes, _ = encode(lab)
    pairs = np.unique(np.stack([c_codes, l_codes], axis=1), axis=0)
    if np.unique(pairs[:, 0]).size != pairs.shape[0]:
        raise ValueError("every cluster must lie within one split_on unit (copies of one original volume)")
    return lab


def _cal_counts(groups: NDArray[Any], clusters: NDArray[Any], cal: NDArray[np.int64],
                rows: Iterable[Any]) -> tuple[list[int], list[int]]:
    """``n_cal_items`` and ``n_cal_volumes`` per report row (a group, or ``"ALL"``):
    items of the calibration volumes and the number of calibration volumes."""
    g_cal, cl_cal = groups[cal], clusters[cal]
    items, vols = [], []
    for grp in rows:
        m = np.ones(cal.size, dtype=bool) if grp == "ALL" else (g_cal == grp)
        items.append(int(m.sum()))
        vols.append(_n_clusters(cl_cal[m]))
    return items, vols


def _fixed_grid(
    scores: NDArray[np.float64], clusters: NDArray[Any], mode: str, n_cal: int, alpha: float,
    level: float, start_mult: float, levels: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """Deployment grid of one cell and its start coverage ``c_{j0}`` (NaN when
    the cell has no start). Weights: every deployment volume 1 for
    ``one_per_cluster`` (the law of the guarantee), every item 1 for ``item``."""
    w = cluster_weights(clusters) if (mode == "one_per_cluster" and clusters.size) else None
    lam, j0 = deployment_grid(scores, n_cal, alpha, level, weights=w, mult=start_mult, coverages=levels)
    return lam, (float("nan") if j0 is None else float(levels[j0]))


def _overall_reason(certs: Iterable[SelectiveCertificate]) -> str:
    """Reason for the Mondrian ``"ALL"`` row: ``"certified"`` (every group),
    ``"partly_certified"``, the shared reason when no group certifies, else
    ``"mixed"``."""
    reasons = [c.reason for c in certs]
    if reasons and all(r == "certified" for r in reasons):
        return "certified"
    if "certified" in reasons:
        return "partly_certified"
    return reasons[0] if len(set(reasons)) == 1 else "mixed"


def evaluate_splits(
    scores: ArrayLike,
    losses: ArrayLike,
    clusters: ArrayLike,
    groups: ArrayLike | None = None,
    *,
    alpha: float,
    delta: float,
    R: int = 100,
    cal_frac: float = 0.5,
    mode: Mode = "item",
    scheme: Scheme = "pooled",
    seed: int = PLAN_SEED,
    stratify: bool = True,
    all_groups: Iterable[Any] | None = None,
    grid: GridKind | ArrayLike = "calibration",
    start_mult: float = PLAN_START_MULT,
    coverages: ArrayLike | None = None,
    rounding: Rounding = "random",
    split_on: ArrayLike | None = None,
    **ltt_kwargs: Any,
) -> pd.DataFrame:
    """Repeated random volume-level calibration/test splits.

    Split ``r`` draws all its randomness from ``default_rng(seed + r)``
    (:func:`rgcal.seeds.split_rng`; the analysis plan, Sec. 5, with the
    default ``seed = 20261104``), so different signals, schemes and studies
    see the same splits. Clusters are split into calibration and test
    (stratified by group when ``stratify``; ``rounding`` as in
    :func:`rgcal.clusters.cluster_split`; on ``split_on`` labels when given,
    see below), and a rule is calibrated with ``scheme``:

    * ``"pooled"``: one LTT threshold from all calibration items;
    * ``"mondrian"``: per-group thresholds, each at ``delta``;
    * ``"mondrian_bonferroni"``: per-group thresholds at ``delta / G``,

    and the realised test metrics are computed per group and for ``"ALL"``.
    For Mondrian rows, ``"ALL"`` pools the answered items of all groups; if
    every group's certificate holds, its risk is ``<= alpha`` too, which
    happens with probability ``>= 1 - G * delta`` (``>= 1 - delta`` with
    Bonferroni).

    ``grid`` selects the candidate thresholds:

    * ``"calibration"`` (default): :func:`rgcal.ltt.ltt_certify` with
      ``ltt_kwargs`` as given (default: distinct calibration scores,
      ``start="first_testable"``). The analysis plan's sensitivity analysis.
    * an array: the same thresholds in every split (``grid`` of
      :func:`rgcal.ltt.ltt_certify`; column value ``"fixed"``).
    * ``"deployment"``: the pre-registered primary (analysis plan, Sec. 10.3).
      In every split, the grid is :func:`rgcal.ltt.deployment_grid` of the
      test half's scores (volume-weighted for ``mode="one_per_cluster"``),
      truncated at the first ``c_j`` (``coverages``, default ``j / 100``)
      with ``c_j * n_cal >= start_mult * m0``, where ``n_cal`` is that
      split's number of calibration units and ``m0 =
      min_calibration_n(alpha, level)``; then a fixed sequence with
      ``start="top"`` and ``min_accept=1``. Mondrian schemes build each
      cell's grid from the cell's own test items and calibration count, at
      the cell's level (Sec. 11.3). ``procedure`` and ``pvalue`` may still be
      passed; ``start``, ``min_accept`` and ``min_accept_frac`` only with the
      values above. With ``mode="one_per_cluster"``, ``rounding="floor"`` and
      ``R = 200`` this is the plan's primary split study; the mean of the
      ``"ALL"`` rows' ``coverage_cw`` is the primary endpoint ``C-bar`` and
      the mean of ``certified`` is ``f+``.

    ``split_on`` (default: ``clusters``) are the labels the 50/50 split is
    drawn on. The nested volume bootstrap of the plan (Sec. 13) passes the
    original volume of every resampled copy here and the copy IDs as
    ``clusters``: all copies of a volume then go to the same side, and the
    calibration draw takes one item per copy.

    Returns a tidy frame with columns ``split, scheme, mode, grid,
    cluster_valid, alpha, delta, group, threshold, certified, reason,
    start_coverage, n_groups_certified, n_cal_items, n_cal_volumes,
    n_cal_used, delta_group, n_test (= n), n_accepted, coverage, risk,
    violation, n_clusters, coverage_cw, risk_cw, violation_cw``.
    ``n_cal_items`` counts every item of the calibration volumes (of the
    row's group, or all of them for ``"ALL"``), ``n_cal_volumes`` the
    calibration volumes, and ``n_cal_used`` the units the certificate was
    computed on (one item per calibration volume in ``one_per_cluster``
    mode, so ``n_cal_used == n_cal_volumes`` there; ``n_cal_items`` in
    ``item`` mode). ``n_test`` and ``n_clusters`` are the test-half items
    and volumes. ``reason`` is the certificate's
    reason (:class:`rgcal.ltt.SelectiveCertificate`; for the Mondrian
    ``"ALL"`` row ``"certified"``, ``"partly_certified"``, the shared reason
    or ``"mixed"``). ``start_coverage`` is ``c_{j0}`` with the deployment grid
    (NaN when the cell has no start, or with the calibration grid). See the
    module docstring on how (not) to read the violation frequency against
    ``delta``.
    """
    s, loss, cl, g = _prep(scores, losses, clusters, groups)
    lkw = _ltt_args(grid, ltt_kwargs)
    kind = grid_kind(grid)
    deploy = kind == "deployment"
    levels = _as_coverages(coverages)
    valid_for_clusters = _cluster_valid(cl, mode)
    have_groups = g is not None
    if g is None:
        g = np.full(s.size, "ALL", dtype=object)
    names = list(pd.unique(pd.Series(g))) if all_groups is None else list(all_groups)
    if not have_groups:
        names = []
    labels = _split_labels(cl, split_on)
    nan = float("nan")
    frames = []
    for r in range(int(R)):
        rng = split_rng(seed, r)
        cal, test = cluster_split(labels, cal_frac, rng, stratify=g if (stratify and have_groups) else None,
                                  rounding=rounding)
        if scheme == "pooled":
            start_cov = nan
            if deploy:
                lkw["grid"], start_cov = _fixed_grid(s[test], cl[test], mode, _n_units(cl[cal], mode), alpha,
                                                     delta, start_mult, levels)
            cert = calibrate(s[cal], loss[cal], alpha, delta, clusters=cl[cal], mode=mode, seed=rng, **lkw)
            acc = cert.accept(s[test])
            rep = per_group_report(acc, loss[test], g[test], alpha, clusters=cl[test],
                                   all_groups=names, thresholds=_thr(cert.threshold))
            rep["certified"] = cert.certified
            rep["reason"] = cert.reason
            rep["start_coverage"] = start_cov
            rep["n_groups_certified"] = int(cert.certified)
            rep["n_cal_used"] = cert.n_cal
            rep["delta_group"] = delta
        elif scheme in ("mondrian", "mondrian_bonferroni"):
            simultaneous = scheme == "mondrian_bonferroni"
            starts: dict[Any, float] = {}
            grids: dict[Any, NDArray[np.float64]] | None = None
            if deploy:
                g_cal, g_test = g[cal], g[test]
                mnames = group_names(pd.unique(pd.Series(g_cal)), names or None)
                level = delta / max(len(mnames), 1) if simultaneous else delta
                grids = {}
                for name in mnames:
                    mc, mt = cal[g_cal == name], test[g_test == name]
                    grids[name], starts[name] = _fixed_grid(s[mt], cl[mt], mode, _n_units(cl[mc], mode), alpha,
                                                            level, start_mult, levels)
            mres = mondrian_calibrate(
                s[cal], loss[cal], g[cal], alpha, delta, all_groups=names or None,
                simultaneous=simultaneous, clusters=cl[cal], mode=mode,
                seed=rng, grids=grids, **lkw,
            )
            acc = mres.accept(s[test], g[test])
            thr = mres.thresholds()
            rep = per_group_report(acc, loss[test], g[test], alpha, clusters=cl[test],
                                   all_groups=names, thresholds=thr)
            certs = mres.certificates
            n_cert = sum(c.certified for c in certs.values())
            rep["certified"] = [(n_cert > 0) if grp == "ALL" else certs[grp].certified for grp in rep["group"]]
            rep["reason"] = [_overall_reason(certs.values()) if grp == "ALL" else certs[grp].reason
                             for grp in rep["group"]]
            rep["start_coverage"] = [starts.get(grp, nan) for grp in rep["group"]]
            rep["n_groups_certified"] = n_cert
            rep["n_cal_used"] = [
                sum(c.n_cal for c in certs.values()) if grp == "ALL" else certs[grp].n_cal
                for grp in rep["group"]
            ]
            rep["delta_group"] = mres.delta_per_group
        else:
            raise ValueError(f"unknown scheme {scheme!r}")
        rep["n_cal_items"], rep["n_cal_volumes"] = _cal_counts(g, cl, cal, rep["group"])
        rep.insert(0, "split", r)
        frames.append(rep)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out = out.rename(columns={"n": "n_test"})
    out["scheme"] = scheme
    out["mode"] = mode
    out["grid"] = kind
    out["cluster_valid"] = valid_for_clusters
    out["alpha"] = float(alpha)
    out["delta"] = float(delta)
    lead = ["split", "scheme", "mode", "grid", "cluster_valid", "alpha", "delta", "group", "threshold",
            "certified", "reason", "start_coverage", "n_groups_certified", "n_cal_items", "n_cal_volumes",
            "n_cal_used", "delta_group", "n_test", "n_accepted", "coverage", "risk", "violation"]
    return out[[c for c in lead if c in out] + [c for c in out if c not in lead]]


def summarize_splits(df: pd.DataFrame, by: Sequence[str] | None = None) -> pd.DataFrame:
    """Aggregate :func:`evaluate_splits` rows over splits.

    Output columns per ``by`` cell: ``R, certified_frac, coverage_mean,
    coverage_q05, coverage_q95, risk_mean, risk_q95, violation_freq,
    n_test_mean, violation_mc_se``; the calibration sizes
    ``n_cal_items_mean, n_cal_volumes_mean, n_cal_used_mean`` (items of the
    calibration volumes, calibration volumes, certificate units; see
    :func:`evaluate_splits`) when present; and the cluster-weighted
    ``coverage_cw_mean, risk_cw_mean, violation_freq_cw`` when present.

    ``violation_mc_se = sqrt(p (1 - p) / R)`` is only the Monte-Carlo error of
    averaging over ``R`` overlapping re-splits of one fixed dataset. It is not
    the uncertainty across datasets, it shrinks towards 0 as ``R`` grows, and
    ``violation_freq +- 2 * violation_mc_se`` must not be compared with
    ``delta`` (module docstring). For ``one_per_cluster`` rows the guarantee
    refers to the volume-weighted law, so ``violation_freq_cw`` is the
    matching realised quantity.
    """
    if by is None:
        candidates = ["run_id", "model", "signal", "loss", "tau", "scheme", "mode", "grid", "cluster_valid",
                      "alpha", "delta", "source", "held_out", "role", "group"]
        by = [c for c in candidates if c in df.columns]
    def q(p: float) -> Callable[[pd.Series], float]:
        def f(x: pd.Series) -> float:
            x = x.astype(float)
            return float(np.nanquantile(x, p)) if x.notna().any() else float("nan")

        return f

    spec: dict[str, tuple[str, Any]] = {
        "R": ("split", "size"),
        "certified_frac": ("certified", "mean"),
        "coverage_mean": ("coverage", "mean"),
        "coverage_q05": ("coverage", q(0.05)),
        "coverage_q95": ("coverage", q(0.95)),
        "risk_mean": ("risk", "mean"),
        "risk_q95": ("risk", q(0.95)),
        "violation_freq": ("violation", "mean"),
        "n_test_mean": ("n_test", "mean"),
    }
    for col in ("n_cal_items", "n_cal_volumes", "n_cal_used"):
        if col in df:
            spec[f"{col}_mean"] = (col, "mean")
    if "coverage_cw" in df:
        spec["coverage_cw_mean"] = ("coverage_cw", "mean")
        spec["risk_cw_mean"] = ("risk_cw", "mean")
        spec["violation_freq_cw"] = ("violation_cw", "mean")
    work = df.copy()
    for col in ("certified", "violation", "violation_cw"):
        if col in work:
            work[col] = work[col].astype(float)
    out = work.groupby(list(by), sort=False, dropna=False).agg(**spec).reset_index()
    out["violation_mc_se"] = np.sqrt(out["violation_freq"] * (1 - out["violation_freq"]) / out["R"])
    return out


# ---------------------------------------------------------- cross-group shift


def cross_group_shift(
    scores: ArrayLike,
    losses: ArrayLike,
    groups: ArrayLike,
    clusters: ArrayLike,
    source_groups: Iterable[Any],
    target_groups: Iterable[Any] | None = None,
    *,
    alpha: float,
    delta: float,
    R: int = 100,
    cal_frac: float = 0.5,
    mode: Mode = "item",
    seed: int = PLAN_SEED,
    grid: GridKind | ArrayLike = "calibration",
    start_mult: float = PLAN_START_MULT,
    coverages: ArrayLike | None = None,
    rounding: Rounding = "random",
    **ltt_kwargs: Any,
) -> pd.DataFrame:
    """Calibrate on source groups, deploy on target groups (descriptive design).

    For each split ``r``, the clusters of the source groups are split
    (``cal_frac`` to calibration, stratified by group), a pooled LTT threshold
    is certified on the source-calibration half and applied to (a) the held-out
    source half (``role="source_heldout"``, in-distribution reference) and (b)
    every item of each target group (``role="target"``). Target rows also carry
    ``exceed_pvalue = P(Bin(n_accepted, alpha) >= errors)``, a one-sided test of
    ``target risk <= alpha`` that treats items as independent (it ignores
    clustering, so read it as descriptive). ``target_groups`` defaults to all
    groups not in the source.

    ``grid="deployment"`` uses the pre-registered fixed grid as in
    :func:`evaluate_splits`, built from the label-free scores of all target
    items (the deployment population; volume-weighted for
    ``one_per_cluster``) and started from the source calibration count, so
    the grid does not depend on the calibration data. The ``source_heldout``
    rows apply the same threshold. Split ``r`` uses ``default_rng(seed + r)``.
    ``n_cal_items`` / ``n_cal_volumes`` / ``n_cal_used`` as in
    :func:`evaluate_splits` (source calibration half).

    This is **not** the plan's H6/H6c design (Sec. 11.4), which splits the
    target into a calibration and a deployment half, builds the grid from
    the target-deployment half and adds a within-target reference arm: use
    :func:`rgcal.shift.shift_splits` / :func:`rgcal.shift.h6c_splits`.
    """
    s, loss, cl, g = _prep(scores, losses, clusters, groups)
    assert g is not None
    lkw = _ltt_args(grid, ltt_kwargs)
    kind = grid_kind(grid)
    levels = _as_coverages(coverages)
    src = list(source_groups)
    all_names = list(pd.unique(pd.Series(g)))
    tgt = [x for x in all_names if x not in src] if target_groups is None else list(target_groups)
    in_src = np.isin(g, np.asarray(src, dtype=object))
    src_idx = np.flatnonzero(in_src)
    tmask = np.isin(g, np.asarray(tgt, dtype=object))
    frames = []
    label = "+".join(map(str, src))
    for r in range(int(R)):
        rng = split_rng(seed, r)
        cal_l, test_l = cluster_split(cl[src_idx], cal_frac, rng, stratify=g[src_idx], rounding=rounding)
        cal, test = src_idx[cal_l], src_idx[test_l]
        start_cov = float("nan")
        if kind == "deployment":
            lkw["grid"], start_cov = _fixed_grid(s[tmask], cl[tmask], mode, _n_units(cl[cal], mode), alpha, delta,
                                                 start_mult, levels)
        cert = calibrate(s[cal], loss[cal], alpha, delta, clusters=cl[cal], mode=mode, seed=rng, **lkw)
        rep_src = per_group_report(cert.accept(s[test]), loss[test], g[test], alpha,
                                   clusters=cl[test], all_groups=src, thresholds=_thr(cert.threshold))
        rep_src["role"] = "source_heldout"
        rep_tgt = per_group_report(cert.accept(s[tmask]), loss[tmask], g[tmask], alpha,
                                   clusters=cl[tmask], all_groups=tgt, thresholds=_thr(cert.threshold))
        rep_tgt["role"] = "target"
        k = np.rint(rep_tgt["risk"].fillna(0.0) * rep_tgt["n_accepted"]).astype(int)
        rep_tgt["exceed_pvalue"] = np.where(
            rep_tgt["n_accepted"] > 0, stats.binom.sf(k - 1, rep_tgt["n_accepted"], alpha), np.nan
        )
        rep = pd.concat([rep_src, rep_tgt], ignore_index=True)
        rep["certified"] = cert.certified
        rep["reason"] = cert.reason
        rep["start_coverage"] = start_cov
        rep["n_cal_items"] = int(cal.size)
        rep["n_cal_volumes"] = _n_clusters(cl[cal])
        rep["n_cal_used"] = cert.n_cal
        rep.insert(0, "split", r)
        frames.append(rep)
    out = pd.concat(frames, ignore_index=True).rename(columns={"n": "n_test"})
    out["source"] = label
    out["mode"] = mode
    out["grid"] = kind
    out["cluster_valid"] = _cluster_valid(cl, mode)
    out["alpha"] = float(alpha)
    out["delta"] = float(delta)
    return out


def leave_one_group_out(
    scores: ArrayLike,
    losses: ArrayLike,
    groups: ArrayLike,
    clusters: ArrayLike,
    *,
    alpha: float,
    delta: float,
    R: int = 100,
    cal_frac: float = 0.5,
    mode: Mode = "item",
    seed: int = PLAN_SEED,
    grid: GridKind | ArrayLike = "calibration",
    start_mult: float = PLAN_START_MULT,
    coverages: ArrayLike | None = None,
    rounding: Rounding = "random",
    **ltt_kwargs: Any,
) -> pd.DataFrame:
    """:func:`cross_group_shift` with each group held out in turn (calibrate on
    all others). Adds a ``held_out`` column. With ``grid="deployment"`` the
    grid comes from all of the held-out group's scores and the threshold is
    applied to all of its items (descriptive). The plan's H6 (Sec. 11.4)
    deploys on the deployment half of the held-out cell:
    :func:`rgcal.shift.shift_splits` with the held-out cell as target."""
    g = np.asarray(groups, dtype=object).reshape(-1)
    names = list(pd.unique(pd.Series(g)))
    frames = []
    for held in names:
        src = [x for x in names if x != held]
        if not src:
            continue
        df = cross_group_shift(scores, losses, g, clusters, src, [held], alpha=alpha, delta=delta,
                               R=R, cal_frac=cal_frac, mode=mode, seed=seed, grid=grid, start_mult=start_mult,
                               coverages=coverages, rounding=rounding, **ltt_kwargs)
        df["held_out"] = held
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
