"""Pooled and Mondrian (per-group) selective-risk calibration, cluster-aware.

* :func:`calibrate` - one LTT certificate from all calibration items
  (``mode="item"``) or from one random item per cluster
  (``mode="one_per_cluster"``, valid under cluster-level exchangeability; see
  :mod:`rgcal.clusters`).
* :func:`mondrian_calibrate` - one certificate per group (group6). By default
  each group is certified at ``delta``, so that for every group ``g``,
  ``P(R_g(lam_g) > alpha) <= delta`` ("per-group" validity). With
  ``simultaneous=True`` each group uses ``delta / G`` (Bonferroni), so that
  ``P(exists g: R_g(lam_g) > alpha) <= delta``. A group that cannot be certified
  (too few items, too many errors, or no calibration items at all) gets an
  uncertifiable certificate and abstains.
* :func:`pooled_calibrate` and :func:`per_group_report` - a single pooled
  threshold plus the realised risk and coverage it gives in each group, which
  shows where a pooled guarantee hides per-group violations.

* :func:`certifiability_table` - before any model is run: how many
  calibration units each cell gets, how many failures it can tolerate at
  all, and whether the start rule of the run lets it certify anything, for
  pre-registering which per-group certificates are reported.

Mondrian selective-risk calibration follows Vovk's Mondrian conformal
prediction applied to LTT; the per-group selective guarantee is the
group-conditional analogue of the SafeGround/LTT certificate.

Per-group claims on clustered data
----------------------------------
Use ``mode="one_per_cluster"`` (or data with one item per cluster) for any
per-group or pooled claim. ``mode="item"`` treats the items of a volume as
independent; it is kept only as the naive comparison (``cluster_valid`` is
False in :mod:`rgcal.evaluate` outputs).

Small groups. Let a group have ``C`` calibration volumes with
``(1 - alpha)^C > delta_group``, i.e. ``C < min_calibration_n``. The
binomial and Hoeffding-Bentkus tests used here never certify such a group:
even with no failure their p-value is ``(1 - alpha)^C > delta_group``.

The general bound is weaker. A null in which each volume fails with
probability just above ``alpha`` gives all-zero losses with probability
about ``(1 - alpha)^C``. So a valid test that rejects all-zero data with
probability ``q`` needs ``q (1 - alpha)^C <= delta_group``. A test that is
monotone in the losses rejects all-zero data most often. It therefore
certifies the group with probability at most
``delta_group / (1 - alpha)^C < 1``, whatever the model. At
``alpha = delta = 0.1`` that is 0.29 for ``C = 10`` and 0.82 for ``C = 20``,
not 0. Only randomised or layout-dependent valid tests reach this bound. A
deterministic monotone test has ``q`` equal to 0 or 1, so ``q = 0``, and it
never certifies; this includes a test on the volume-level failure count. A
volume-level test that pools every item of a volume is a test over the same
``C`` units and obeys the same bound.

The floor is 22 volumes per group at ``alpha = delta = 0.1``, or 39 with
Bonferroni over six groups. The run's start rule can raise it, e.g. to
``1.5 m0`` with the pre-registered deployment grid.
:func:`certifiability_table` lists the cells that clear the floor under the
start rule of the run.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from .clusters import SeedLike, as_rng, cluster_weights, encode, one_per_cluster
from .ltt import SelectiveCertificate, _as_coverages, ltt_certify, start_index
from .pvalues import min_calibration_n

__all__ = [
    "Mode",
    "calibrate",
    "MondrianResult",
    "mondrian_calibrate",
    "pooled_calibrate",
    "per_group_report",
    "certifiability_table",
    "max_errors_at_full_coverage",
    "min_calibration_n",
    "group_names",
]

Mode = Literal["item", "one_per_cluster"]


def group_names(present: Iterable[Any], all_groups: Iterable[Any] | None = None) -> list[Any]:
    """Groups reported by Mondrian calibration: ``all_groups`` (default: the
    groups ``present``) followed by any present group it misses. Its length
    is ``G`` for the Bonferroni split ``delta / G``."""
    present = list(present)
    names = present if all_groups is None else list(all_groups)
    for extra in present:
        if extra not in names:
            names.append(extra)
    return names


def _subsample(
    n: int, clusters: ArrayLike | None, mode: Mode, seed: SeedLike
) -> NDArray[np.int64]:
    if mode == "item":
        return np.arange(n)
    if mode == "one_per_cluster":
        if clusters is None:
            raise ValueError("mode='one_per_cluster' needs cluster ids")
        cl = np.asarray(clusters).reshape(-1)
        if cl.size != n:
            raise ValueError("clusters must have one id per item")
        return one_per_cluster(cl, seed)
    raise ValueError(f"unknown mode {mode!r}")


def calibrate(
    scores: ArrayLike,
    losses: ArrayLike,
    alpha: float,
    delta: float,
    *,
    clusters: ArrayLike | None = None,
    mode: Mode = "item",
    seed: SeedLike = None,
    **ltt_kwargs: Any,
) -> SelectiveCertificate:
    """LTT certificate from calibration data, optionally one item per cluster.

    ``mode="item"`` treats items as i.i.d. (naive when items are clustered).
    ``mode="one_per_cluster"`` first draws one random item per cluster
    (seedable) and certifies on those, which is valid when clusters are
    exchangeable. Extra keyword arguments go to :func:`rgcal.ltt.ltt_certify`
    (``grid``, ``min_accept``, ``pvalue``, ``procedure``, ``start``).
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    loss = np.asarray(losses, dtype=np.float64).reshape(-1)
    idx = _subsample(s.size, clusters, mode, seed)
    return ltt_certify(s[idx], loss[idx], alpha, delta, **ltt_kwargs)


@dataclass(eq=False)
class MondrianResult:
    """Per-group certificates.

    ``certificates[g].threshold is None`` means group ``g`` is uncertifiable and
    abstains on every query.
    """

    certificates: dict[Any, SelectiveCertificate]
    alpha: float
    delta: float
    delta_per_group: float
    simultaneous: bool
    mode: str

    def thresholds(self) -> dict[Any, float | None]:
        return {g: c.threshold for g, c in self.certificates.items()}

    def uncertifiable(self) -> list[Any]:
        return [g for g, c in self.certificates.items() if not c.certified]

    def accept(self, scores: ArrayLike, groups: ArrayLike) -> NDArray[np.bool_]:
        """Acceptance mask: each query uses its own group's threshold. Queries in
        groups without a certificate are not accepted."""
        s = np.asarray(scores, dtype=np.float64).reshape(-1)
        g = np.asarray(groups, dtype=object).reshape(-1)
        out = np.zeros(s.size, dtype=bool)
        for grp, cert in self.certificates.items():
            if cert.threshold is None:
                continue
            m = g == grp
            out[m] = s[m] >= cert.threshold
        return out

    def table(self) -> pd.DataFrame:
        rows = []
        for g, c in self.certificates.items():
            rows.append(
                {
                    "group": g,
                    "threshold": np.nan if c.threshold is None else c.threshold,
                    "certified": c.certified,
                    "reason": c.reason,
                    "n_cal": c.n_cal,
                    "n_min": c.n_min,
                    "min_accept": c.min_accept,
                    "n_accepted": c.n_accepted,
                    "cal_coverage": c.cal_coverage,
                    "cal_risk": c.cal_risk,
                    "pvalue": c.pvalue,
                    "delta_group": self.delta_per_group,
                }
            )
        return pd.DataFrame(rows)


def mondrian_calibrate(
    scores: ArrayLike,
    losses: ArrayLike,
    groups: ArrayLike,
    alpha: float,
    delta: float,
    *,
    all_groups: Iterable[Any] | None = None,
    simultaneous: bool = False,
    clusters: ArrayLike | None = None,
    mode: Mode = "item",
    seed: SeedLike = None,
    grids: Mapping[Any, ArrayLike] | None = None,
    **ltt_kwargs: Any,
) -> MondrianResult:
    """Mondrian (group-conditional) LTT calibration.

    Parameters
    ----------
    groups
        Group label per calibration item (e.g. group6).
    all_groups
        Groups to report. Groups listed here but absent from the calibration
        data get an uncertifiable certificate (reason ``"empty_calibration"``).
        Default: the groups present in ``groups``.
    simultaneous
        ``False``: each group is certified at ``delta`` (per-group validity).
        ``True``: Bonferroni, ``delta / G`` per group with ``G = len(all_groups)``,
        giving simultaneous validity over groups.
    clusters, mode, seed
        As in :func:`calibrate`. In ``"one_per_cluster"`` mode the draw is done
        within each group, keyed on ``(group, cluster)``.
    grids
        Optional per-group candidate thresholds (``grid`` of
        :func:`rgcal.ltt.ltt_certify`), e.g. each cell's own
        :func:`rgcal.ltt.deployment_grid` from its deployment half (analysis
        plan, Sec. 11.3). A group missing from the mapping gets an empty grid
        and is uncertifiable (``"empty_grid"``). Do not also pass ``grid``.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    loss = np.asarray(losses, dtype=np.float64).reshape(-1)
    g = np.asarray(groups, dtype=object).reshape(-1)
    if not (s.size == loss.size == g.size):
        raise ValueError("scores, losses and groups must have the same length")
    if grids is not None and "grid" in ltt_kwargs:
        raise ValueError("pass either grids (per group) or grid (shared), not both")
    names = group_names(pd.unique(pd.Series(g)), all_groups)
    n_groups = max(len(names), 1)
    d_group = delta / n_groups if simultaneous else delta
    rng = as_rng(seed)
    cl = None if clusters is None else np.asarray(clusters).reshape(-1)
    certs: dict[Any, SelectiveCertificate] = {}
    for name in names:
        m = np.flatnonzero(g == name)
        sub_cl = None if cl is None else cl[m]
        kw = dict(ltt_kwargs)
        if grids is not None:
            kw["grid"] = grids.get(name, np.zeros(0))
        certs[name] = calibrate(
            s[m], loss[m], alpha, d_group, clusters=sub_cl, mode=mode, seed=rng, **kw
        )
    return MondrianResult(certs, float(alpha), float(delta), float(d_group), simultaneous, mode)


def pooled_calibrate(
    scores: ArrayLike,
    losses: ArrayLike,
    alpha: float,
    delta: float,
    *,
    clusters: ArrayLike | None = None,
    mode: Mode = "item",
    seed: SeedLike = None,
    **ltt_kwargs: Any,
) -> SelectiveCertificate:
    """Pooled calibration: one threshold for all groups (alias of :func:`calibrate`)."""
    return calibrate(
        scores, losses, alpha, delta, clusters=clusters, mode=mode, seed=seed, **ltt_kwargs
    )


def per_group_report(
    accept: ArrayLike,
    losses: ArrayLike,
    groups: ArrayLike,
    alpha: float,
    *,
    clusters: ArrayLike | None = None,
    all_groups: Iterable[Any] | None = None,
    thresholds: Mapping[Any, float | None] | float | None = None,
) -> pd.DataFrame:
    """Realised selective risk and coverage per group for a given acceptance mask.

    Columns: ``group, n, n_accepted, coverage, risk, violation`` and, if
    ``clusters`` is given, the cluster-weighted ``coverage_cw, risk_cw,
    violation_cw`` (every cluster has weight 1 within its group). ``risk`` is NaN
    and ``violation`` False when nothing is accepted. A final row ``"ALL"``
    covers all items.

    ``thresholds`` adds a ``threshold`` column: a mapping gives per-group values
    (missing or ``None`` -> NaN), a float one value for every row. ``None``
    (the default) adds no column, so pass ``float("nan")`` for an
    uncertifiable single threshold.
    """
    acc = np.asarray(accept, dtype=bool).reshape(-1)
    loss = np.asarray(losses, dtype=np.float64).reshape(-1)
    g = np.asarray(groups, dtype=object).reshape(-1)
    names = list(pd.unique(pd.Series(g))) if all_groups is None else list(all_groups)
    cl = None if clusters is None else np.asarray(clusters).reshape(-1)
    rows = []
    for name in [*names, "ALL"]:
        m = np.ones(g.size, dtype=bool) if name == "ALL" else (g == name)
        row = _realised(acc[m], loss[m], alpha, None if cl is None else cl[m])
        row["group"] = name
        if isinstance(thresholds, Mapping):
            thr = thresholds.get(name)
            row["threshold"] = np.nan if thr is None else thr
        elif thresholds is not None:
            row["threshold"] = thresholds
        rows.append(row)
    cols = ["group"] + [c for c in rows[0] if c != "group"]
    return pd.DataFrame(rows)[cols]


def _realised(
    acc: NDArray[np.bool_], loss: NDArray[np.float64], alpha: float,
    clusters: NDArray[Any] | None,
) -> dict[str, Any]:
    n = int(acc.size)
    n_acc = int(acc.sum())
    risk = float(loss[acc].mean()) if n_acc else float("nan")
    row: dict[str, Any] = {
        "n": n,
        "n_accepted": n_acc,
        "coverage": n_acc / n if n else float("nan"),
        "risk": risk,
        "violation": bool(n_acc > 0 and risk > alpha),
    }
    if clusters is not None:
        row["n_clusters"] = 0
        row["coverage_cw"] = float("nan")
        row["risk_cw"] = float("nan")
        row["violation_cw"] = False
        if n:
            w = cluster_weights(clusters)
            wa = float(w[acc].sum())
            row["n_clusters"] = int(encode(clusters)[1].size)
            row["coverage_cw"] = wa / float(w.sum())
            if wa > 0:
                row["risk_cw"] = float((w * loss)[acc].sum() / wa)
                row["violation_cw"] = bool(row["risk_cw"] > alpha)
    return row


# --------------------------------------------------------------- feasibility


def max_errors_at_full_coverage(n: int, alpha: float, delta: float) -> int:
    """Largest number of failures ``k`` among ``n`` accepted calibration units
    that still certifies ``risk <= alpha`` at level ``delta``
    (``BinomCDF(k; n, alpha) <= delta``). ``-1`` means not even ``k = 0``
    certifies, i.e. ``n < min_calibration_n(alpha, delta)``."""
    n = int(n)
    if n <= 0:
        return -1
    k = np.arange(n + 1)
    ok = np.flatnonzero(stats.binom.cdf(k, n, float(alpha)) <= float(delta))
    return int(ok[-1]) if ok.size else -1


def certifiability_table(
    groups: ArrayLike,
    clusters: ArrayLike | None,
    alpha: float | Sequence[float],
    delta: float | Sequence[float],
    *,
    cal_frac: float = 0.5,
    mode: Mode = "one_per_cluster",
    all_groups: Iterable[Any] | None = None,
    min_accept: int | Mapping[tuple[float, float, str], int] = 1,
    min_accept_frac: float = 0.0,
    start_mult: float | None = None,
    coverages: ArrayLike | None = None,
) -> pd.DataFrame:
    """What each calibration cell can certify at all, before any model is run.

    Uses only the group and cluster layout of the item table (no predictions),
    so it can be computed and pre-registered now. For every ``alpha``,
    ``delta`` and scheme (``"pooled"`` -> group ``"ALL"``; ``"mondrian"`` at
    ``delta``; ``"mondrian_bonferroni"`` at ``delta / G``) it reports:

    * ``n_items``, ``n_clusters`` and ``n_cal_units``: the calibration units
      (volumes for ``mode="one_per_cluster"``, items for ``"item"``) after a
      volume-disjoint split with ``cal_frac``, rounded down per group (exact
      for ``rounding="floor"`` in :func:`rgcal.clusters.cluster_split`; the
      default randomised rounding gives this or one more);
    * ``level`` and ``n_min = min_calibration_n(alpha, level)``;
    * ``max_errors_full_coverage``: the most failures among *all*
      calibration units that still certify (``-1``: impossible even with no
      failure);
    * ``min_coverage = n_min / n_cal_units``: the smallest calibration
      coverage that the binomial/HB tests can ever certify (``> 1`` means
      never);
    * ``start_rule``, ``n_start`` and ``start_coverage``: where the fixed
      sequence of the run starts (below);
    * ``certifiable``: ``n_cal_units >= n_start``, i.e. the run's start rule
      leaves something to test. A cell that fails it is never certified by
      that run;
    * ``reason``: ``"certifiable"``; ``"below_n_min"`` (``n_cal_units <
      n_min``: the binomial/HB tests never certify the cell, and any valid
      test monotone in the losses does so with probability at most
      ``level / (1 - alpha)^n_cal_units``; module docstring); or
      ``"below_start"`` (``n_min <= n_cal_units < n_start``: the run's start
      rule leaves nothing to test);
    * ``cluster_valid``: False for ``mode="item"`` when some cluster has more
      than one item (the naive mode; never use it for per-group claims).

    Start rules (pass the ones the run uses; :func:`rgcal.analysis.analyze`
    does):

    * ``start_mult=None`` (default): data-dependent grid with
      ``start="first_testable"``. ``n_start = max(n_min, m,
      ceil(min_accept_frac * n_cal_units))`` with ``m = min_accept``, which
      may be a mapping ``(alpha, delta, scheme) -> int`` (as for the
      continuous loss in ``analyze``). ``start_coverage = n_start /
      n_cal_units``: about the calibration coverage of the first test.
    * ``start_mult=x``: the pre-registered deployment grid
      (:func:`rgcal.ltt.deployment_grid`, ``start="top"``), which starts at
      ``j0``, the first ``c_j`` with ``c_j * n_cal_units >= x * n_min``.
      ``n_start = x * n_min``; ``start_coverage = c_{j0}`` (NaN when there is
      no ``j0``). With ``x = 1.5`` this is the uncertifiable-cell rule of the
      analysis plan (Sec. 12: ``n_cal < 1.5 m0``). ``min_accept`` and
      ``min_accept_frac`` must keep their defaults.

    Parameters
    ----------
    groups
        Group label per item (e.g. group6).
    clusters
        Cluster (volume) id per item; ``None`` makes every item its own cluster.
    alpha, delta
        Target risk(s) and certificate failure probability(ies); lists are crossed.
    cal_frac
        Fraction of each group's volumes used for calibration.
    mode
        ``"one_per_cluster"`` (units = volumes) or ``"item"`` (units = items).
    all_groups
        Groups to report (and ``G`` for Bonferroni). Default: groups present.
    min_accept, min_accept_frac, start_mult, coverages
        The run's start rule (above). ``coverages`` are the grid's levels
        ``c_j`` (default ``j / 100``).
    """
    if not (0.0 < cal_frac <= 1.0):
        raise ValueError("cal_frac must lie in (0, 1]")
    if mode not in ("item", "one_per_cluster"):
        raise ValueError(f"unknown mode {mode!r}")
    if not (0.0 <= float(min_accept_frac) < 1.0):
        raise ValueError(f"min_accept_frac must lie in [0, 1), got {min_accept_frac!r}")
    if start_mult is not None and (
        isinstance(min_accept, Mapping) or int(min_accept) != 1 or float(min_accept_frac) != 0.0
    ):
        raise ValueError("start_mult (deployment grid) fixes min_accept = 1 and min_accept_frac = 0")
    levels = _as_coverages(coverages)
    g = np.asarray(groups, dtype=object).reshape(-1)
    cl = np.arange(g.size) if clusters is None else np.asarray(clusters).reshape(-1)
    if cl.size != g.size:
        raise ValueError("groups and clusters must have the same length")
    names = group_names(pd.unique(pd.Series(g)), all_groups)
    codes, uniq = encode(cl)
    cluster_valid = mode == "one_per_cluster" or bool(np.bincount(codes, minlength=uniq.size).max(initial=0) <= 1)
    layout = {}
    for name in names:
        m = g == name
        n_items = int(m.sum())
        n_cl = int(np.unique(codes[m]).size)
        units = n_cl if mode == "one_per_cluster" else n_items
        layout[name] = (n_items, n_cl, int(math.floor(cal_frac * units + 1e-9)))
    total = (
        int(g.size),
        int(uniq.size),
        sum(v[2] for v in layout.values()),
    )
    alphas = [float(a) for a in np.atleast_1d(np.asarray(alpha, dtype=float))]
    deltas = [float(d) for d in np.atleast_1d(np.asarray(delta, dtype=float))]
    rows = []
    for a in alphas:
        for d in deltas:
            cells = [("pooled", "ALL", total, d)]
            cells += [("mondrian", name, layout[name], d) for name in names]
            cells += [("mondrian_bonferroni", name, layout[name], d / max(len(names), 1)) for name in names]
            for scheme, name, (n_items, n_cl, n_cal), level in cells:
                n_min = min_calibration_n(a, level)
                if start_mult is None:
                    m_acc = _min_accept_for(min_accept, a, d, scheme)
                    n_start: float = max(n_min, m_acc, math.ceil(float(min_accept_frac) * n_cal - 1e-9))
                    start_cov = n_start / n_cal if n_cal else float("inf")
                    rule = "first_testable"
                else:
                    n_start = float(start_mult) * n_min
                    j0 = start_index(n_cal, a, level, mult=start_mult, coverages=levels)
                    start_cov = float("nan") if j0 is None else float(levels[j0])
                    rule = f"deployment_grid(start_mult={float(start_mult):g})"
                certifiable = n_cal >= n_start - 1e-9
                reason = "certifiable" if certifiable else ("below_n_min" if n_cal < n_min else "below_start")
                rows.append(
                    {
                        "alpha": a,
                        "delta": d,
                        "scheme": scheme,
                        "group": name,
                        "mode": mode,
                        "n_items": n_items,
                        "n_clusters": n_cl,
                        "n_cal_units": n_cal,
                        "level": level,
                        "n_min": n_min,
                        "max_errors_full_coverage": max_errors_at_full_coverage(n_cal, a, level),
                        "min_coverage": n_min / n_cal if n_cal else float("inf"),
                        "start_rule": rule,
                        "n_start": n_start,
                        "start_coverage": start_cov,
                        "certifiable": bool(certifiable),
                        "reason": reason,
                        "cluster_valid": cluster_valid,
                    }
                )
    return pd.DataFrame(rows)


def _min_accept_for(
    min_accept: int | Mapping[tuple[float, float, str], int], alpha: float, delta: float, scheme: str
) -> int:
    """``min_accept`` for one table cell (a mapping is keyed by ``(alpha, delta, scheme)``)."""
    if not isinstance(min_accept, Mapping):
        return int(min_accept)
    try:
        return int(min_accept[(alpha, delta, scheme)])
    except KeyError:
        raise ValueError(f"min_accept has no entry for (alpha={alpha:g}, delta={delta:g}, {scheme!r})") from None
