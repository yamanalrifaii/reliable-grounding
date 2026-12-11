"""Statistical building blocks shared by the hypothesis tests (plan Sec. 13).

* Multiplicity: :func:`holm` (step-down, FWER) and :func:`bonferroni_level`.
* Bootstrap inference: :func:`bootstrap_pvalue` (the plan's one-sided ``(1 + #{D* <= 0}) /
  (B + 1)``, Sec. 11.2), :func:`percentile_ci`, :func:`one_sided_bounds`.
* Resampling: :func:`resample_volumes` draws volumes with replacement and gives every copy a new
  ID while keeping the original volume (Field & Welsh; Sec. 13), as the nested bootstrap needs.
* Fixed-quantity statistics: :func:`auroc` (Mann-Whitney, ties counted 1/2), :func:`kendall_tau_b`.

Seeds follow Sec. 5: bootstrap replicate ``b`` uses ``default_rng(20261104 + 10_000 + b)``
(:func:`rgcal.seeds.bootstrap_rng`).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from rgcal.clusters import encode

__all__ = [
    "HolmResult",
    "holm",
    "bonferroni_level",
    "bootstrap_pvalue",
    "percentile_ci",
    "one_sided_bounds",
    "Resample",
    "resample_volumes",
    "auroc",
    "kendall_tau_b",
    "weighted_mean",
    "nanmean",
]


# ------------------------------------------------------------------------------------ multiplicity


@dataclass(frozen=True)
class HolmResult:
    """Holm step-down procedure at FWER ``level``.

    ``adjusted`` are the Holm-adjusted p-values (monotone, capped at 1); ``reject`` is
    ``adjusted <= level``. NaN p-values are never rejected and do not count in the family size.
    """

    pvalues: NDArray[np.float64]
    adjusted: NDArray[np.float64]
    reject: NDArray[np.bool_]
    level: float


def holm(pvalues: ArrayLike, level: float = 0.05) -> HolmResult:
    """Holm (1979) step-down: sort ``p_(1) <= ... <= p_(m)``, reject ``H_(i)`` while
    ``p_(i) <= level / (m - i + 1)``; stop at the first failure.

    The adjusted p-value of ``H_(i)`` is ``max_{k <= i} min(1, (m - k + 1) p_(k))``, so
    ``adjusted <= level`` is exactly the step-down rejection set. FWER <= ``level`` under any
    dependence. Used for H4 (4 comparisons), H5 and H6 (6 cells) and H7 (Sec. 13).
    """
    p = np.asarray(pvalues, dtype=np.float64).reshape(-1)
    if not (0.0 < float(level) < 1.0):
        raise ValueError(f"level must lie in (0, 1), got {level!r}")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    adj = np.full(p.size, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    m = ok.size
    if m:
        order = ok[np.argsort(p[ok], kind="stable")]
        raw = (m - np.arange(m)) * p[order]
        adj[order] = np.minimum(1.0, np.maximum.accumulate(raw))
    reject = np.where(np.isnan(adj), False, adj <= float(level))
    return HolmResult(p, adj, reject.astype(bool), float(level))


def bonferroni_level(delta: float, m: int) -> float:
    """Per-statement level ``delta / m`` of a Bonferroni family of ``m`` statements
    (``U_c``: ``m = 10``, Sec. 10.7; frontier: ``m = 40``, Sec. 10.8a; rule on other signals:
    ``m = 5``, Sec. 14.1)."""
    if int(m) < 1:
        raise ValueError("m must be >= 1")
    return float(delta) / int(m)


# ------------------------------------------------------------------------------------ bootstrap


def bootstrap_pvalue(replicates: ArrayLike, *, nan_as_null: bool = True) -> float:
    """One-sided bootstrap p-value of ``H0: D <= 0`` against ``D > 0`` (Sec. 11.2).

    ``p = (1 + #{D*_b <= 0}) / (B + 1)``. A NaN replicate (the statistic is undefined on that
    resample, e.g. no answered split in a cell) counts as ``D* <= 0`` when ``nan_as_null``
    (conservative: no evidence of ``D > 0``); otherwise it is dropped and ``B`` shrinks.
    """
    d = np.asarray(replicates, dtype=np.float64).reshape(-1)
    nan = np.isnan(d)
    if nan_as_null:
        k = int(np.sum(d[~nan] <= 0.0)) + int(nan.sum())
        b = d.size
    else:
        k = int(np.sum(d[~nan] <= 0.0))
        b = int((~nan).sum())
    return (1.0 + k) / (b + 1.0)


def percentile_ci(replicates: ArrayLike, level: float = 0.95, axis: int = 0) -> tuple[Any, Any]:
    """Two-sided percentile interval ``(q_{(1-level)/2}, q_{(1+level)/2})`` ignoring NaN."""
    r = np.asarray(replicates, dtype=np.float64)
    tail = (1.0 - float(level)) / 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices give NaN bounds
        lo = np.nanquantile(r, tail, axis=axis)
        hi = np.nanquantile(r, 1.0 - tail, axis=axis)
    return lo, hi


def one_sided_bounds(replicates: ArrayLike, level: float = 0.95, axis: int = 0) -> tuple[Any, Any]:
    """One-sided percentile bounds at ``level``: the lower bound ``q_{1 - level}`` and the
    upper bound ``q_{level}`` (H6b, Sec. 11.4: "one-sided 95% lower bound")."""
    r = np.asarray(replicates, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.nanquantile(r, 1.0 - float(level), axis=axis)
        hi = np.nanquantile(r, float(level), axis=axis)
    return lo, hi


@dataclass(frozen=True)
class Resample:
    """One volume-bootstrap resample (Sec. 13).

    ``idx`` are item indices into the original arrays (copies of a volume are contiguous);
    ``copy`` labels each resampled volume copy with a new integer ID (the calibration unit and
    the deployment weight unit); ``orig`` is the original volume's integer code, on which the
    50/50 split is drawn (``split_on``) so that all copies of a volume land on the same side.
    """

    idx: NDArray[np.int64]
    copy: NDArray[np.int64]
    orig: NDArray[np.int64]


def resample_volumes(clusters: ArrayLike, rng: np.random.Generator) -> Resample:
    """Draw as many volumes as there are, with replacement; every copy gets a new ID.

    The draw ``rng.integers(0, n_volumes, size=n_volumes)`` is the one of
    :func:`rgcal.evaluate.cluster_bootstrap`, so a given replicate generator picks the same
    volumes in both.
    """
    codes, uniq = encode(clusters)
    n_cl = uniq.size
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes, minlength=n_cl)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    pick = rng.integers(0, n_cl, size=n_cl)
    sz = sizes[pick]
    offsets = np.arange(int(sz.sum())) - np.repeat(np.cumsum(sz) - sz, sz)
    idx = order[np.repeat(starts[pick], sz) + offsets]
    copy = np.repeat(np.arange(n_cl, dtype=np.int64), sz)
    orig = np.repeat(pick.astype(np.int64), sz)
    return Resample(idx.astype(np.int64), copy, orig)


# ------------------------------------------------------------------------------- fixed statistics


def auroc(scores: ArrayLike, positives: ArrayLike) -> float:
    """Area under the ROC curve of ``scores`` for ``positives`` (Mann-Whitney U / (n1 n0)).

    Ties count 1/2; ``-inf`` scores are allowed (lowest). NaN when one class is empty.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(positives, dtype=bool).reshape(-1)
    if s.size != y.size:
        raise ValueError("scores and labels differ in length")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    finite = np.where(np.isneginf(s), np.nan, s)
    lo = np.nanmin(finite) - 1.0 if np.isfinite(finite).any() else 0.0
    s2 = np.where(np.isneginf(s), lo, s)
    ranks = stats.rankdata(s2)
    u = float(ranks[y].sum()) - n1 * (n1 + 1) / 2.0
    return u / (n1 * n0)


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-b between two score vectors over the same models (ties handled; Sec. 9.2)."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.size < 2:
        return float("nan")
    return float(stats.kendalltau(xa, ya, variant="b").statistic)


def weighted_mean(values: ArrayLike, weights: ArrayLike) -> float:
    """``sum(w v) / sum(w)`` (NaN when the weights sum to 0)."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    tot = float(w.sum())
    return float((w * v).sum() / tot) if tot > 0 else float("nan")


def nanmean(x: ArrayLike, axis: int | None = None) -> Any:
    """Mean ignoring NaN, NaN where every value is NaN, without warnings."""
    a = np.asarray(x, dtype=np.float64)
    ok = ~np.isnan(a)
    cnt = ok.sum(axis=axis)
    tot = np.where(ok, a, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return float(out) if np.ndim(out) == 0 else out
