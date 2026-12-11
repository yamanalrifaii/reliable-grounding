"""Analysis seeds of the pre-registered plan (``docs/analysis_plan.md``, Sec. 5).

The plan fixes two families of random streams:

* **split** ``r`` (``r = 0..R-1``): ``numpy.random.default_rng(20261104 + r)``
  (:func:`split_rng`). Every split-based study in :mod:`rgcal` draws all of
  split ``r``'s randomness from this one generator, in a fixed order: the
  volume-disjoint 50/50 split (:func:`rgcal.clusters.cluster_split`, one
  permutation per stratum in sorted stratum order), then the one-item-per-volume
  calibration draw (:func:`rgcal.clusters.one_per_cluster`), then anything a
  study adds after that (the Conformal Alignment test batch and the
  random-signal baseline of :mod:`rgcal.weaker`). Studies that use the same
  ``seed``, ``R`` and split options therefore see the same splits and, for the
  pooled one-per-volume certificate, the same calibration units.
* **bootstrap** replicate ``b``: ``numpy.random.default_rng(20261104 + 10_000 +
  b)`` (:func:`bootstrap_rng`), used by :func:`rgcal.evaluate.cluster_bootstrap`
  for an integer seed.

The two families are disjoint as long as ``R <= BOOTSTRAP_OFFSET`` (10,000;
the plan uses ``R = 200`` and at most ``B = 2,000``), so split 0 no longer
shares its stream with the cluster bootstrap. (The earlier
``default_rng([seed, r])`` made split 0 equal to ``default_rng(seed)``
because numpy ignores trailing zeros of a seed list, and that was also the
bootstrap's stream.)
"""

from __future__ import annotations

import numpy as np

__all__ = ["PLAN_SEED", "BOOTSTRAP_OFFSET", "split_seed", "bootstrap_seed", "split_rng", "bootstrap_rng"]

#: The plan's analysis seed (Sec. 5).
PLAN_SEED: int = 20261104
#: Offset of the bootstrap streams from the split streams (Sec. 5: ``20261104 + 10_000 + b``).
BOOTSTRAP_OFFSET: int = 10_000


def split_seed(seed: int, r: int) -> int:
    """Integer seed of split ``r``: ``seed + r`` (plan Sec. 5 with ``seed = 20261104``)."""
    if int(r) < 0:
        raise ValueError(f"split index must be >= 0, got {r!r}")
    return int(seed) + int(r)


def bootstrap_seed(seed: int, b: int) -> int:
    """Integer seed of bootstrap replicate ``b``: ``seed + 10_000 + b`` (plan Sec. 5)."""
    if int(b) < 0:
        raise ValueError(f"bootstrap index must be >= 0, got {b!r}")
    return int(seed) + BOOTSTRAP_OFFSET + int(b)


def split_rng(seed: int, r: int) -> np.random.Generator:
    """``numpy.random.default_rng(seed + r)``: the generator of split ``r``."""
    return np.random.default_rng(split_seed(seed, r))


def bootstrap_rng(seed: int, b: int) -> np.random.Generator:
    """``numpy.random.default_rng(seed + 10_000 + b)``: the generator of bootstrap replicate ``b``."""
    return np.random.default_rng(bootstrap_seed(seed, b))
