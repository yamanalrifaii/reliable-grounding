"""Valid p-values for the null "risk exceeds alpha".

Every certificate in :mod:`rgcal` comes from testing, for a candidate abstention
threshold ``lam``, the null hypothesis

    H_lam :  R(lam) > alpha,      R(lam) = E[ loss | s >= lam ]           (selective risk)

with a p-value that is *super-uniform* under the null, i.e.
``P_{H_lam}(p <= u) <= u`` for every ``u`` in [0, 1]. Learn-then-Test
(LTT; Angelopoulos, Bates, Candès, Jordan & Lei, "Learn then Test: Calibrating
predictive algorithms to achieve risk control", arXiv:2110.01052, 2021) then
certifies the rejected thresholds with a family-wise-error-rate (FWER)
controlling procedure; see :mod:`rgcal.ltt`.

Why the conditional (selective) risk can be tested with an ordinary one-sample
test
--------------------------------------------------------------------------------
Let calibration items ``(s_i, L_i)`` be i.i.d. For a fixed ``lam`` let
``N = #{i : s_i >= lam}`` be the number accepted and ``K = sum_{s_i >= lam} L_i``
the accepted loss. Because each item is selected using only its own score,
conditional on ``N = n`` the accepted items are ``n`` i.i.d. draws from the law of
``(s, L)`` given ``s >= lam``. Hence

* binary loss:   ``K | N = n  ~  Binomial(n, R(lam))``;
* bounded loss:  ``K | N = n`` is a sum of ``n`` i.i.d. [0, 1] variables with
  mean ``R(lam)``.

A p-value that is valid for every fixed ``n`` is therefore valid conditionally on
``N`` and, by averaging, unconditionally. When ``n = 0`` there is no evidence and
the p-value is 1. This is the same reduction used for selective classification
in Angelopoulos & Bates, "A gentle introduction to conformal prediction and
distribution-free uncertainty quantification" (arXiv:2107.07511, Sec. 5), and
by SafeGround (Wang, Fan & Wang, arXiv:2602.02419, ICLR 2026), which uses the
dual Clopper-Pearson upper bound.

Functions accept NumPy arrays and broadcast.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special, stats

__all__ = [
    "binomial_pvalue",
    "hoeffding_pvalue",
    "bentkus_pvalue",
    "hb_pvalue",
    "clopper_pearson_upper",
    "min_calibration_n",
    "min_certifiable_n",
    "kl_bernoulli",
]


def _check_alpha(alpha: float) -> None:
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")


def binomial_pvalue(k: ArrayLike, n: ArrayLike, alpha: float) -> NDArray[np.float64]:
    """Exact binomial p-value for ``H0: R > alpha`` given ``k`` errors among ``n``.

    ``p = P(Binomial(n, alpha) <= k) = BinomCDF(k; n, alpha)``, and ``p = 1`` when
    ``n = 0``.

    Derivation. Under H0 with true risk ``R > alpha``, ``K ~ Bin(n, R)`` (see the
    module docstring), and ``Bin(n, R)`` stochastically dominates
    ``Bin(n, alpha)``. Writing ``F_r`` for the CDF of ``Bin(n, r)``, for any
    ``u``: ``P_R(F_alpha(K) <= u) <= P_R(F_R(K) <= u) <= u`` because
    ``F_alpha >= F_R`` pointwise and ``F_R(K)`` is super-uniform for discrete
    ``K``. This is the "binomial tail" p-value of LTT (Angelopoulos et al., 2021,
    Sec. 3) specialised to a 0/1 loss.

    Duality: ``binomial_pvalue(k, n, alpha) <= delta`` if and only if the
    one-sided ``1 - delta`` Clopper-Pearson upper confidence bound on the risk,
    :func:`clopper_pearson_upper`, is ``<= alpha``.

    Parameters
    ----------
    k : array_like of int
        Number of errors among the accepted items (``0 <= k <= n``).
    n : array_like of int
        Number of accepted items.
    alpha : float
        Target risk level in (0, 1).
    """
    _check_alpha(alpha)
    k_arr = np.asarray(k, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    k_arr, n_arr = np.broadcast_arrays(k_arr, n_arr)
    if np.any(k_arr < 0) or np.any(k_arr > n_arr) or np.any(n_arr < 0):
        raise ValueError("need 0 <= k <= n")
    p = np.ones(k_arr.shape, dtype=np.float64)
    pos = n_arr > 0
    if np.any(pos):
        p[pos] = stats.binom.cdf(k_arr[pos], n_arr[pos], alpha)
    return np.minimum(p, 1.0)


def kl_bernoulli(a: ArrayLike, b: float) -> NDArray[np.float64]:
    """Bernoulli KL divergence ``h1(a, b) = a log(a/b) + (1-a) log((1-a)/(1-b))``.

    Uses the convention ``0 log 0 = 0``.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    return special.rel_entr(a_arr, b) + special.rel_entr(1.0 - a_arr, 1.0 - b)


def _ceil_sum(loss_sum: NDArray[np.float64]) -> NDArray[np.float64]:
    # Guard against floating-point noise such as 2.0000000000004 for an integer sum.
    return np.ceil(np.round(loss_sum, 9))


def hoeffding_pvalue(
    risk_hat: ArrayLike, n: ArrayLike, alpha: float
) -> NDArray[np.float64]:
    """Hoeffding p-value ``exp(-n h1(min(risk_hat, alpha), alpha))``.

    Hoeffding (1963, Thm. 1): for i.i.d. (or independent) variables in [0, 1]
    with mean ``R`` and empirical mean ``R_hat``, ``P(R_hat <= t) <=
    exp(-n h1(t, R))`` for ``t <= R``. Because ``h1(t, .)`` increases on
    ``[t, 1]``, the bound is largest at the boundary ``R = alpha`` of
    ``H0: R > alpha``, which gives the p-value above (Bates, Angelopoulos, Lei,
    Malik & Jordan, "Distribution-free, risk-controlling prediction sets",
    JACM 2021, Sec. 3; LTT Sec. 3). ``n = 0`` gives 1.
    """
    _check_alpha(alpha)
    r = np.asarray(risk_hat, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    r, n_arr = np.broadcast_arrays(r, n_arr)
    t = np.minimum(np.clip(r, 0.0, 1.0), alpha)
    with np.errstate(invalid="ignore"):
        p = np.exp(-n_arr * kl_bernoulli(t, alpha))
    return np.where(n_arr > 0, np.minimum(p, 1.0), 1.0)


def bentkus_pvalue(
    risk_hat: ArrayLike, n: ArrayLike, alpha: float
) -> NDArray[np.float64]:
    """Bentkus p-value ``e * P(Binomial(n, alpha) <= ceil(n * risk_hat))``.

    Bentkus (2004, "On Hoeffding's inequalities", Ann. Probab.): for independent
    variables in [0, 1] with mean ``R``, ``P(n R_hat <= x) <= e *
    P(Bin(n, R) <= ceil(x))``; the right-hand side is non-increasing in ``R``,
    so it is largest at ``R = alpha`` under ``H0: R > alpha`` (Bates et al.,
    2021, Sec. 3; LTT Sec. 3). Clipped at 1; ``n = 0`` gives 1.
    """
    _check_alpha(alpha)
    r = np.asarray(risk_hat, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    r, n_arr = np.broadcast_arrays(r, n_arr)
    p = np.ones(r.shape, dtype=np.float64)
    pos = n_arr > 0
    if np.any(pos):
        k = np.minimum(_ceil_sum(np.clip(r[pos], 0.0, 1.0) * n_arr[pos]), n_arr[pos])
        p[pos] = np.minimum(math.e * stats.binom.cdf(k, n_arr[pos], alpha), 1.0)
    return p


def hb_pvalue(risk_hat: ArrayLike, n: ArrayLike, alpha: float) -> NDArray[np.float64]:
    """Hoeffding-Bentkus p-value for a loss bounded in [0, 1].

    ``p_HB = min( exp(-n h1(min(R_hat, alpha), alpha)),
                  e * P(Bin(n, alpha) <= ceil(n R_hat)) )``

    exactly as in LTT (Angelopoulos et al., 2021, Sec. 3) and RCPS
    (Bates et al., 2021). The minimum of two valid p-values is not valid in
    general, but here both are derived from tail bounds on the *same* statistic
    ``R_hat`` and ``P(R_hat <= t) <= min(bound_H(t), bound_B(t))``, so
    ``P(p_HB <= u) <= u`` still holds: if ``p_HB <= u`` then ``R_hat <= t*`` where
    ``t*`` is the larger of the two bounds' inversion points, and the bound attaining
    ``t*`` controls ``P(R_hat <= t*) <= u``.

    For the selective risk, ``R_hat`` is the mean loss among the ``n`` accepted
    calibration items; conditional on ``n`` they are i.i.d. with mean
    ``R(lam)`` (module docstring).
    """
    return np.minimum(
        hoeffding_pvalue(risk_hat, n, alpha), bentkus_pvalue(risk_hat, n, alpha)
    )


def clopper_pearson_upper(k: ArrayLike, n: ArrayLike, delta: float) -> NDArray[np.float64]:
    """One-sided ``1 - delta`` Clopper-Pearson upper confidence bound on a rate.

    ``UCB = Beta^{-1}(1 - delta; k + 1, n - k)`` for ``k < n`` and 1 otherwise
    (also 1 when ``n = 0``). ``UCB <= alpha`` iff
    ``binomial_pvalue(k, n, alpha) <= delta`` (up to ties at equality), which is
    the form used by SafeGround (arXiv:2602.02419).
    """
    if not (0.0 < float(delta) < 1.0):
        raise ValueError(f"delta must lie in (0, 1), got {delta!r}")
    k_arr = np.asarray(k, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    k_arr, n_arr = np.broadcast_arrays(k_arr, n_arr)
    out = np.ones(k_arr.shape, dtype=np.float64)
    ok = (n_arr > 0) & (k_arr < n_arr)
    if np.any(ok):
        out[ok] = stats.beta.ppf(1.0 - delta, k_arr[ok] + 1.0, n_arr[ok] - k_arr[ok])
    return out


def min_calibration_n(alpha: float, delta: float) -> int:
    """Smallest number of accepted items that can certify ``risk <= alpha``.

    Even with zero errors the binomial (and Hoeffding-Bentkus) p-value is
    ``(1 - alpha)^n``, so certification at level ``delta`` needs
    ``(1 - alpha)^n <= delta``, i.e. ``n >= log(delta) / log(1 - alpha)``.
    For example ``(alpha, delta) = (0.1, 0.1) -> 22``, ``(0.1, 0.05) -> 29``,
    ``(0.05, 0.05) -> 59``. With a Bonferroni split over ``G`` groups use
    ``delta / G``.
    """
    _check_alpha(alpha)
    if not (0.0 < float(delta) < 1.0):
        raise ValueError(f"delta must lie in (0, 1), got {delta!r}")
    n = max(1, math.ceil(math.log(delta) / math.log1p(-alpha)))
    # Repair possible off-by-one from floating-point rounding of the log ratio.
    while n > 1 and (1.0 - alpha) ** (n - 1) <= delta:
        n -= 1
    while (1.0 - alpha) ** n > delta:
        n += 1
    return n


def min_certifiable_n(
    alpha: float,
    delta: float,
    risk_hat: float = 0.0,
    pvalue: str = "binomial",
    n_max: int = 1_000_000,
) -> int:
    """Smallest accepted-set size ``N`` at which an empirical risk ``risk_hat``
    is certified at level ``delta`` (``p <= delta`` for ``H0: R > alpha``).

    ``pvalue="binomial"`` uses ``floor(risk_hat * N)`` errors and the exact
    binomial p-value; ``pvalue="hb"`` uses :func:`hb_pvalue` with
    ``R_hat = risk_hat``. With ``risk_hat = 0`` both equal
    :func:`min_calibration_n`. Because of the integer rounding inside the
    p-values, an ``N`` slightly above the returned value can occasionally fail
    again; the value is meant for choosing a data-independent ``min_accept``
    (for example ``risk_hat = alpha / 2``: "start testing where an empirical
    risk of half the target can be certified"), not as a decision rule.

    Raises ``ValueError`` if ``risk_hat >= alpha`` (never certifiable) or if no
    ``N <= n_max`` works.
    """
    _check_alpha(alpha)
    if not (0.0 < float(delta) < 1.0):
        raise ValueError(f"delta must lie in (0, 1), got {delta!r}")
    r = float(risk_hat)
    if not (0.0 <= r < float(alpha)):
        raise ValueError(f"risk_hat must lie in [0, alpha), got {risk_hat!r}")
    if pvalue not in ("binomial", "hb"):
        raise ValueError(f"unknown pvalue kind {pvalue!r}")
    lo = 1
    while lo <= n_max:
        hi = min(n_max, max(2 * lo, 1024))
        n = np.arange(lo, hi + 1, dtype=np.float64)
        if pvalue == "binomial":
            p = binomial_pvalue(np.floor(r * n + 1e-9), n, alpha)
        else:
            p = hb_pvalue(np.full(n.shape, r), n, alpha)
        hit = np.flatnonzero(p <= delta)
        if hit.size:
            return int(n[hit[0]])
        lo = hi + 1
    raise ValueError(f"no N <= {n_max} certifies risk_hat={r} at alpha={alpha}, delta={delta}")
