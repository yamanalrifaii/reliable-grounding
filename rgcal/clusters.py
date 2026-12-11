"""Cluster-aware sampling and volume-disjoint splits.

U-MRG items are clustered: several targets per slice, several slices per volume,
patient or video. Items in the same cluster (``volume_group``) are not
independent, so a binomial test that counts them as independent overstates the
effective sample size. Two remedies are provided:

* :func:`one_per_cluster` draws one item uniformly at random from each
  calibration cluster. If clusters are exchangeable (i.i.d. at the cluster
  level), the drawn items are i.i.d. from the *cluster-then-item* law: pick a
  cluster, then an item uniformly within it. The LTT guarantee then holds for a
  test query drawn the same way, i.e. with every volume weighted equally. When
  cluster sizes vary and correlate with difficulty, this differs from the
  item-uniform law, so evaluate it with cluster weights (``risk_cw`` columns in
  :mod:`rgcal.evaluate`).
* :func:`cluster_split` keeps calibration and test volume-disjoint, which is
  required for any held-out evaluation to be honest.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "Rounding",
    "as_rng",
    "encode",
    "one_per_cluster",
    "cluster_split",
    "cluster_weights",
]

SeedLike = int | Sequence[int] | np.random.Generator | None
Rounding = Literal["random", "floor"]


def as_rng(seed: SeedLike) -> np.random.Generator:
    """``np.random.Generator`` from an int, a sequence of ints, a Generator or None."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def encode(labels: ArrayLike) -> tuple[NDArray[np.int64], NDArray[np.object_]]:
    """Integer codes for arbitrary hashable labels: ``(codes, uniques)``."""
    raw = np.asarray(labels).reshape(-1)
    if raw.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=object)
    if raw.dtype.kind in "iubfU":
        uniq, codes = np.unique(raw, return_inverse=True)
        return codes.reshape(-1).astype(np.int64), uniq.astype(object)
    arr = raw.astype(object)
    if all(isinstance(x, str) for x in arr):
        uniq, codes = np.unique(arr.astype(str), return_inverse=True)
        return codes.reshape(-1).astype(np.int64), uniq.astype(object)
    # Mixed labels: key on repr so that 1 and "1" stay distinct.
    keys = np.array([("s:" + x) if isinstance(x, str) else "r:" + repr(x) for x in arr])
    _, first, codes = np.unique(keys, return_index=True, return_inverse=True)
    return codes.reshape(-1).astype(np.int64), arr[first]


def one_per_cluster(clusters: ArrayLike, seed: SeedLike = None) -> NDArray[np.int64]:
    """Indices of one uniformly random item per cluster (sorted ascending).

    Valid for LTT under cluster-level exchangeability; see the module docstring
    for the law the guarantee then refers to.
    """
    codes, _ = encode(clusters)
    if codes.size == 0:
        return np.zeros(0, dtype=np.int64)
    rng = as_rng(seed)
    keys = rng.random(codes.size)
    order = np.lexsort((keys, codes))
    first = np.ones(order.size, dtype=bool)
    first[1:] = codes[order][1:] != codes[order][:-1]
    return np.sort(order[first])


def _majority_label(cluster_codes: NDArray[np.int64], strata_codes: NDArray[np.int64],
                    n_clusters: int) -> NDArray[np.int64]:
    """Most frequent stratum per cluster (ties: smallest stratum code)."""
    n_strata = int(strata_codes.max()) + 1 if strata_codes.size else 0
    counts = np.zeros((n_clusters, max(n_strata, 1)), dtype=np.int64)
    np.add.at(counts, (cluster_codes, strata_codes), 1)
    return counts.argmax(axis=1)


def cluster_split(
    clusters: ArrayLike,
    cal_frac: float = 0.5,
    seed: SeedLike = None,
    stratify: ArrayLike | None = None,
    *,
    rounding: Rounding = "random",
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Random volume-disjoint calibration/test split.

    Each cluster goes entirely to calibration or to test. With ``stratify``
    (for example the group6 labels) the clusters of each stratum are split
    separately, a cluster being assigned to its most frequent stratum. The
    number of calibration clusters in a stratum with ``C`` clusters is
    ``floor(cal_frac * C + U)``, ``U ~ Uniform(0, 1)``, for
    ``rounding="random"``; this randomised rounding keeps the expected
    fraction exact for tiny strata. ``rounding="floor"`` uses
    ``floor(cal_frac * C)``, the fixed count of the analysis plan (Sec. 10.2:
    ``floor(G_c / 2)`` calibration volumes per cell), so ``n_cal`` and hence
    the pre-registered start ``j0`` are the same in every split.

    Returns
    -------
    cal_idx, test_idx
        Sorted item indices.
    """
    if not (0.0 < cal_frac < 1.0):
        raise ValueError("cal_frac must lie in (0, 1)")
    if rounding not in ("random", "floor"):
        raise ValueError(f"unknown rounding {rounding!r}")
    codes, uniq = encode(clusters)
    n_clusters = uniq.size
    rng = as_rng(seed)
    if n_clusters == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    if stratify is None:
        strata = np.zeros(n_clusters, dtype=np.int64)
    else:
        s_codes, _ = encode(stratify)
        if s_codes.size != codes.size:
            raise ValueError("stratify must have one label per item")
        strata = _majority_label(codes, s_codes, n_clusters)
    is_cal = np.zeros(n_clusters, dtype=bool)
    for st in np.unique(strata):
        members = np.flatnonzero(strata == st)
        perm = rng.permutation(members)
        jitter = rng.random() if rounding == "random" else 1e-9
        k = int(np.floor(cal_frac * members.size + jitter))
        is_cal[perm[:k]] = True
    item_cal = is_cal[codes]
    return np.flatnonzero(item_cal), np.flatnonzero(~item_cal)


def cluster_weights(clusters: ArrayLike) -> NDArray[np.float64]:
    """Weights ``1 / size(cluster)`` so that every cluster has total weight 1."""
    codes, uniq = encode(clusters)
    sizes = np.bincount(codes, minlength=uniq.size)
    return 1.0 / sizes[codes]
