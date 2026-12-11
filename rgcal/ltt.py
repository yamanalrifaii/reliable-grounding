"""Learn-then-Test selective-risk certificates plus two baselines with other semantics.

Three different guarantees (report the one you actually computed)
-----------------------------------------------------------------
A query is *answered* when its confidence ``s >= lam`` and *fails* when ``L = 1``
(``Dice < tau``), or has loss ``L = 1 - Dice`` in the continuous variant.

1. **Selective (conditional) risk, PAC.** :func:`ltt_certify`,
   :func:`ltt_selective_threshold`, :func:`ltt_selective_threshold_hb`::

       P_cal[ E(L | s >= lam_hat) <= alpha ] >= 1 - delta

   "Among answered queries, at most a fraction alpha fail", holding with
   probability at least ``1 - delta`` over the calibration draw, for an
   exchangeable test query. This is the paper's guarantee. It follows the
   selective-classification example of Learn-then-Test (Angelopoulos, Bates,
   Candès, Jordan & Lei, arXiv:2110.01052, 2021; Angelopoulos & Bates,
   arXiv:2107.07511, Sec. 5) and is what SafeGround (arXiv:2602.02419) targets
   for GUI grounding, here with multiplicity-correct fixed-sequence testing.

2. **Joint risk, in expectation.** :func:`crc_joint_threshold`::

       E_{cal, test}[ L * 1{s >= lam_hat} ] <= alpha

   i.e. ``P(answered and fail) <= alpha`` (conformal risk control;
   Angelopoulos, Bates, Fisch, Lei & Schuster, arXiv:2208.02814, ICLR 2024).
   Because ``P(fail | answered) = joint / coverage``, at coverage ``c`` this
   only implies a conditional risk ``<= alpha / c``. It is not a selective-risk
   guarantee and it is not PAC.

3. **False discovery rate on a test batch.** :func:`conformal_alignment_select`::

       E[ #{answered and fail} / max(1, #answered) ] <= alpha

   Conformal Alignment (Gui, Jin & Ren, NeurIPS 2024) built on conformal
   selection (Jin & Candès, JMLR 2023). It is an expectation over calibration
   and the whole test batch, and it needs the test scores at selection time.

Fixed-sequence testing and its validity
---------------------------------------
For each grid threshold ``lam_1 > lam_2 > ... `` (most to least selective) we
test ``H_j: R(lam_j) > alpha`` with a valid p-value (:mod:`rgcal.pvalues`),
reject while ``p_j <= delta`` and stop at the first non-rejection; the output
is the least selective rejected threshold ``lam_hat`` (maximum coverage).

* *Fixed grid, ``start="top"``.* The classical fixed-sequence argument: the
  first true null ``j*`` in the order must be rejected before any later null
  can be, so ``FWER <= P(p_{j*} <= delta) <= delta`` with no assumption on the
  shape of ``R`` (LTT, Sec. 4). Hence ``R(lam_hat) <= alpha`` with probability
  ``>= 1 - delta``.

* *``start="first_testable"`` (default).* When ``N(lam) < n_min =
  min_calibration_n(alpha, delta)`` the p-value is ``>= (1 - alpha)^N > delta``
  even with zero errors, so the most selective thresholds can never be
  rejected and a sequence starting there certifies nothing. The default
  therefore starts at the first threshold with
  ``N(lam) >= max(min_accept, n_min)``, which depends on the scores only. This
  is the usual practice (Angelopoulos & Bates, arXiv:2107.07511, Sec. 5, drops
  thresholds with too few accepted points). It is exactly valid whenever
  ``R(lam)`` is non-increasing in ``lam`` (for instance whenever
  ``P(L = 1 | s)`` is non-increasing in ``s``). Proof: the bad thresholds then
  form a suffix ``j >= j_b`` of the grid. If the start ``j_0 <= j_b``, a bad
  output needs ``H_{j_b}`` rejected; given ``N_{j_b}``, ``K_{j_b} ~
  Bin(N_{j_b}, R(lam_{j_b}))`` with ``R > alpha``, so this has probability
  ``<= delta``. If ``j_0 > j_b``, the event ``{j_0 = j}`` is determined by
  ``(N_{j-1}, N_j)``; given these counts the accepted items split into the
  ``N_{j-1}`` items above ``lam_{j-1}`` (risk ``R(lam_{j-1}) > alpha``) and the
  items in ``[lam_j, lam_{j-1})``, whose risk is ``>= R(lam_j) > alpha`` by
  monotonicity, so the test at ``j`` rejects with probability ``<= delta``.
  Summing over the disjoint events gives ``P(bad output) <= delta``.

* *Default grid* (``grid=None``) is the set of distinct calibration scores,
  which is data-dependent. For scores with a finite support it gives the same
  calibration accepted sets and p-values as the fixed grid "all support
  points" (an unobserved support point accepts the same calibration items as
  the next observed point above it), but **not** the same rule: where the
  fixed grid certifies an unobserved support point ``u``, the default grid
  returns the observed point just above ``u``, so its threshold is at least as
  high (at least as selective) and a test item scored in between is accepted
  by one rule and not by the other. The two are equivalent in validity under
  the monotone assumption above. For continuous scores the default grid is the
  dense-grid limit. If a strictly data-independent grid is required, pass
  ``grid`` computed from other data (or fixed in advance).

* ``procedure="bonferroni"`` rejects every ``j`` with ``p_j <= delta / G``
  (``G`` = grid size). On a **fixed (data-independent) grid** it is valid for
  *any* shape of ``R``, also with the ``first_testable`` start, because each
  p-value is valid conditionally on ``N_j`` and a union bound covers the
  ``G`` fixed hypotheses. With the default (data-dependent) grid this
  argument does not apply as stated. ``procedure="uncorrected"`` picks the
  least selective threshold with ``p_j <= delta`` (a scan with no
  multiplicity correction, as in SafeGround's ``sup`` rule). It is **not**
  valid and exists only as an ablation.

Which configuration rests on which assumption
---------------------------------------------
All configurations need exchangeable (i.i.d.) calibration and test units:
items in ``mode="item"``, volumes in ``mode="one_per_cluster"``
(:mod:`rgcal.calibration`).

* Default (``grid=None``, ``start="first_testable"``, fixed sequence): valid
  when ``R(lam)`` is non-increasing in ``lam`` (selective risk falls as the
  rule gets more selective). This is the *monotone selective-risk assumption*;
  state it wherever the default certificate is called distribution-free.
* Assumption-free (any shape of ``R``): a fixed grid chosen without the
  calibration losses, with ``start="top"`` (fixed sequence) or with
  ``procedure="bonferroni"``.

The pre-registered primary (analysis plan, Sec. 10.3) is of the second kind:
the grid of :func:`deployment_grid` (the deployment half's label-free score
quantiles at coverages ``c_j = j / 100``, truncated at the start ``j0`` of
:func:`start_index`) with ``start="top"`` and ``min_accept=1``. The default
configuration is its pre-specified sensitivity analysis.
:func:`rgcal.evaluate.evaluate_splits` and :func:`rgcal.analysis.analyze`
build this grid in every split with ``grid="deployment"``.

Deployment grid and start
-------------------------
:func:`coverage_grid` maps each coverage ``c_j`` to the most selective
threshold that answers at least a fraction ``c_j`` of a (volume-weighted)
deployment sample; items with score ``-inf`` (no mask) count in the
denominator but are never answered. :func:`start_index` gives ``j0``, the
first ``j`` with ``c_j * n_cal >= mult * m0`` (``m0 =
min_calibration_n(alpha, delta)``, ``mult = 1.5`` in the plan), which
depends on ``n_cal``, ``alpha`` and ``delta`` only. If no ``j`` qualifies
(``n_cal < mult * m0``) the cell is uncertifiable and the grid is empty.

``min_accept`` and power
------------------------
The fixed sequence stops at its first non-rejection, so where it starts
largely decides the certified coverage. With ``min_accept = 1`` the first test
is on the ``n_min`` most confident items only (22 at ``alpha = delta =
0.1``): one confident error there (binary loss) certifies nothing, and with
the Hoeffding-Bentkus p-value the first test needs a mean loss of essentially
0 (about ``1e-4`` at ``N = 22``), so a continuous-loss run is vacuous by
construction. ``min_accept`` (an absolute count) and ``min_accept_frac`` (a
fraction of the calibration units) move the start to a larger accepted set.
Both must be fixed in advance, from ``alpha``, ``delta`` and the calibration
size only (never from the losses). Validity is unaffected. Coverage below the
start can then no longer be certified. :func:`rgcal.analysis.analyze`
pre-registers ``min_accept_frac = 0.1`` and, for the continuous loss, a
``min_accept`` at which an empirical risk of ``alpha / 2`` can be certified
(:func:`rgcal.pvalues.min_certifiable_n`).

Coverage is monotone in ``alpha`` whenever the starting point does not move
with ``alpha`` (``start="top"``, or ``min_accept >= min_calibration_n`` for the
smallest ``alpha`` used); with the default start, large tie blocks in the scores
can make the certified coverage at a larger ``alpha`` smaller, because the
sequence then starts earlier and can stop there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .pvalues import binomial_pvalue, hb_pvalue, min_calibration_n

__all__ = [
    "PValueKind",
    "Procedure",
    "Start",
    "SelectiveCertificate",
    "ltt_certify",
    "ltt_selective_threshold",
    "ltt_selective_threshold_hb",
    "JointRiskCertificate",
    "crc_joint_threshold",
    "SelectionResult",
    "conformal_alignment_select",
    "apply_threshold",
    "acceptance_counts",
    "COVERAGE_LEVELS",
    "PLAN_START_MULT",
    "coverage_grid",
    "start_index",
    "deployment_grid",
]

PValueKind = Literal["binomial", "hb"]
Procedure = Literal["fixed_sequence", "bonferroni", "uncorrected"]
Start = Literal["first_testable", "top"]

#: Coverage levels ``c_j = j / 100``, ``j = 1..100``, of the pre-registered grid.
COVERAGE_LEVELS: NDArray[np.float64] = np.arange(1, 101) / 100.0
#: Pre-registered start multiplier: ``j0`` is the first ``j`` with ``c_j n_cal >= 1.5 m0``.
PLAN_START_MULT: float = 1.5


# --------------------------------------------------------------------------- utils


def _as_scores(scores: ArrayLike) -> NDArray[np.float64]:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if np.isnan(s).any():
        raise ValueError(
            "scores contain NaN; convert missing signals first "
            "(rgcal.signals.to_confidence maps NaN to -inf)"
        )
    return s


def _as_losses(losses: ArrayLike, n: int, binary: bool) -> NDArray[np.float64]:
    loss = np.asarray(losses, dtype=np.float64).reshape(-1)
    if loss.size != n:
        raise ValueError(f"scores and losses differ in length ({n} vs {loss.size})")
    if not np.all(np.isfinite(loss)) or np.any(loss < 0.0) or np.any(loss > 1.0):
        raise ValueError("losses must be finite and lie in [0, 1]")
    if binary and not np.all((loss == 0.0) | (loss == 1.0)):
        raise ValueError(
            "the binomial p-value needs a 0/1 loss; use pvalue='hb' for a "
            "continuous loss such as 1 - Dice"
        )
    return loss


def _check_levels(alpha: float, delta: float) -> None:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must lie in (0, 1), got {delta!r}")


def acceptance_counts(
    scores: ArrayLike, losses: ArrayLike, grid: ArrayLike
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """For each threshold ``lam`` in ``grid`` return ``N(lam) = #{s >= lam}`` and the
    accepted loss sum ``sum_{s >= lam} L``. Runs in ``O((n + |grid|) log n)``."""
    s = _as_scores(scores)
    loss = np.asarray(losses, dtype=np.float64).reshape(-1)
    g = np.asarray(grid, dtype=np.float64).reshape(-1)
    order = np.argsort(-s, kind="stable")
    neg_sorted = -s[order]  # ascending
    cum = np.concatenate(([0.0], np.cumsum(loss[order])))
    n_acc = np.searchsorted(neg_sorted, -g, side="right").astype(np.int64)
    return n_acc, cum[n_acc]


def apply_threshold(scores: ArrayLike, threshold: float | None) -> NDArray[np.bool_]:
    """Boolean acceptance mask ``s >= threshold``; ``None`` accepts nothing."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if threshold is None:
        return np.zeros(s.shape, dtype=bool)
    return s >= threshold


# ------------------------------------------------------- pre-registered fixed grid


def _as_coverages(coverages: ArrayLike | None) -> NDArray[np.float64]:
    if coverages is None:
        return COVERAGE_LEVELS
    c = np.asarray(coverages, dtype=np.float64).reshape(-1)
    if c.size == 0 or np.any(~np.isfinite(c)) or np.any(c <= 0.0) or np.any(c > 1.0):
        raise ValueError("coverages must be a non-empty list of values in (0, 1]")
    if np.any(np.diff(c) <= 0.0):
        raise ValueError("coverages must be strictly increasing")
    return c


def coverage_grid(
    scores: ArrayLike,
    coverages: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Label-free thresholds ``lam_j`` that answer a fraction ``c_j`` of a sample.

    ``lam_j = max{t in scores, t > -inf : W(s >= t) / W(all) >= c_j}``: the
    most selective threshold that answers at least ``c_j`` of the (weighted)
    sample, i.e. the weighted upper ``(1 - c_j)`` quantile. Items with score
    ``-inf`` (no non-empty mask) count in ``W(all)`` but are never answered;
    when no finite threshold reaches ``c_j``, ``lam_j`` is the smallest finite
    score, which answers every item with a finite score (analysis plan,
    Sec. 10.3). The result is aligned with ``coverages`` and non-increasing;
    ties give repeated values (:func:`ltt_certify` collapses them). It is all
    NaN when no score is finite.

    Parameters
    ----------
    scores
        Confidence per deployment item (higher = more confident); NaN not allowed.
    coverages
        Increasing coverage levels in (0, 1]. Default :data:`COVERAGE_LEVELS`.
    weights
        Non-negative item weights, e.g. :func:`rgcal.clusters.cluster_weights`
        for the volume-weighted law (every volume has weight 1). Default: 1.
    """
    s = _as_scores(scores)
    c = _as_coverages(coverages)
    w = np.ones(s.size) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.size != s.size:
        raise ValueError("weights must have one value per score")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite and non-negative")
    out = np.full(c.size, np.nan)
    live = s > -np.inf
    total = float(w.sum())
    if total <= 0.0 or not live.any():
        return out
    order = np.argsort(-s[live], kind="stable")
    ss = s[live][order]
    cum = np.cumsum(w[live][order]) / total
    is_last = np.ones(ss.size, dtype=bool)  # last item of each tie block (descending)
    is_last[:-1] = ss[1:] != ss[:-1]
    ends = np.flatnonzero(is_last)
    idx = np.searchsorted(cum[ends], c - 1e-12, side="left")  # first block reaching c_j
    return ss[ends][np.minimum(idx, ends.size - 1)]


def start_index(
    n_cal: int,
    alpha: float,
    delta: float,
    *,
    mult: float = PLAN_START_MULT,
    coverages: ArrayLike | None = None,
) -> int | None:
    """0-based index ``j0`` of the first coverage with ``c_j * n_cal >= mult * m0``.

    ``m0 = min_calibration_n(alpha, delta)`` is the zero-error minimum. With
    the default ``mult = 1.5`` and ``c_j = j / 100`` this is the pre-registered
    start of the analysis plan (Sec. 10.3) and of ``docs/power/power_ltt.py``
    (``start_index``); at ``n_cal = 299``, ``alpha = 0.2``, ``delta = 0.1``:
    ``1.5 m0 = 16.5`` and ``c_{j0} = 0.06``. It depends on ``n_cal``,
    ``alpha`` and ``delta`` only. ``None`` means no level qualifies
    (``n_cal < mult * m0``): the cell is uncertifiable. For a Bonferroni split
    over groups pass ``delta / G``.
    """
    c = _as_coverages(coverages)
    if not float(mult) > 0.0:
        raise ValueError(f"mult must be positive, got {mult!r}")
    if int(n_cal) < 0:
        raise ValueError("n_cal must be >= 0")
    need = float(mult) * min_calibration_n(alpha, delta)
    ok = np.flatnonzero(c * int(n_cal) >= need - 1e-9)
    return int(ok[0]) if ok.size else None


def deployment_grid(
    scores: ArrayLike,
    n_cal: int,
    alpha: float,
    delta: float,
    *,
    weights: ArrayLike | None = None,
    mult: float = PLAN_START_MULT,
    coverages: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], int | None]:
    """Pre-registered fixed grid ``[lam_{j0}, ..., lam_J]`` and its start ``j0``.

    ``lam_j`` from :func:`coverage_grid` on the deployment half's scores
    (label-free and independent of the calibration data), ``j0`` from
    :func:`start_index` with the number of calibration units ``n_cal``.
    Repeated thresholds are collapsed to their first occurrence. The grid is
    empty when ``j0`` is ``None`` (uncertifiable) or no deployment score is
    finite. Use it as ``ltt_certify(..., grid=grid, start="top",
    min_accept=1)`` (analysis plan, Sec. 10.3, item 5).
    """
    c = _as_coverages(coverages)
    j0 = start_index(n_cal, alpha, delta, mult=mult, coverages=c)
    if j0 is None:
        return np.zeros(0, dtype=np.float64), None
    lam = coverage_grid(scores, c, weights)[j0:]
    lam = lam[~np.isnan(lam)]
    if lam.size:
        lam = lam[np.concatenate(([True], lam[1:] != lam[:-1]))]
    return lam, j0


# ------------------------------------------------------------------ LTT certificate


@dataclass(frozen=True, eq=False)
class SelectiveCertificate:
    """Result of a Learn-then-Test selective-risk calibration.

    Attributes
    ----------
    threshold
        Accept a query when ``s >= threshold``. ``None`` means *uncertifiable*:
        no threshold could be certified, so the rule abstains on everything.
    alpha, delta
        Target conditional risk and miscoverage of the certificate.
    n_cal
        Calibration items used.
    n_accepted, loss_sum
        Calibration items accepted at ``threshold`` and their total loss.
    pvalue
        p-value of the certified threshold (``nan`` if uncertifiable).
    n_min
        Smallest acceptance count that can be certified at the test level.
    min_accept
        Effective minimum acceptance count,
        ``max(min_accept, ceil(min_accept_frac * n_cal))``; the default start
        is the first threshold with ``N >= max(min_accept, n_min)``.
    reason
        ``"certified"``, ``"empty_calibration"``, ``"empty_grid"`` (no
        candidate threshold, e.g. a :func:`deployment_grid` without a start),
        ``"too_few_accepted"`` (no threshold accepts ``max(min_accept,
        n_min)`` items, or with ``start="top"`` the first one does not) or
        ``"not_rejected"`` (the first tested threshold was not rejected).
    grid, n_accept_grid, loss_sum_grid, pvalues
        Per-threshold diagnostics (grid in decreasing order).
    """

    threshold: float | None
    alpha: float
    delta: float
    n_cal: int
    n_accepted: int
    loss_sum: float
    pvalue: float
    pvalue_kind: str
    procedure: str
    start: str
    n_min: int
    min_accept: int
    n_tested: int
    reason: str
    grid: NDArray[np.float64] = field(repr=False)
    n_accept_grid: NDArray[np.int64] = field(repr=False)
    loss_sum_grid: NDArray[np.float64] = field(repr=False)
    pvalues: NDArray[np.float64] = field(repr=False)

    @property
    def certified(self) -> bool:
        return self.threshold is not None

    @property
    def cal_coverage(self) -> float:
        return self.n_accepted / self.n_cal if self.n_cal else 0.0

    @property
    def cal_risk(self) -> float:
        return self.loss_sum / self.n_accepted if self.n_accepted else float("nan")

    def accept(self, scores: ArrayLike) -> NDArray[np.bool_]:
        """Acceptance mask for new scores (all ``False`` when uncertifiable)."""
        return apply_threshold(scores, self.threshold)


def _pvalues(
    kind: PValueKind, loss_sum: NDArray[np.float64], n_acc: NDArray[np.int64], alpha: float
) -> NDArray[np.float64]:
    if kind == "binomial":
        return binomial_pvalue(np.rint(loss_sum), n_acc, alpha)
    if kind == "hb":
        with np.errstate(invalid="ignore", divide="ignore"):
            r_hat = np.where(n_acc > 0, loss_sum / np.maximum(n_acc, 1), 0.0)
        return hb_pvalue(r_hat, n_acc, alpha)
    raise ValueError(f"unknown pvalue kind {kind!r}")


def ltt_certify(
    scores: ArrayLike,
    losses: ArrayLike,
    alpha: float,
    delta: float,
    grid: ArrayLike | None = None,
    min_accept: int = 1,
    *,
    min_accept_frac: float = 0.0,
    pvalue: PValueKind = "binomial",
    procedure: Procedure = "fixed_sequence",
    start: Start = "first_testable",
) -> SelectiveCertificate:
    """Certify an abstention threshold with Learn-then-Test.

    Guarantee (``procedure="fixed_sequence"``, see the module docstring for the
    exact conditions; the default grid and start assume a selective risk that
    is non-increasing in the threshold): with probability ``>= 1 - delta`` over
    i.i.d. calibration data, ``E[L | s >= lam_hat] <= alpha`` for an
    exchangeable test point, i.e. ``P(Dice < tau | answered) <= alpha`` for the
    0/1 loss.

    Certified coverage depends heavily on ``min_accept`` / ``min_accept_frac``
    (module docstring, "min_accept and power"). The defaults here (``1`` and
    ``0``) are the bare primitive; analyses should pre-register larger values.

    Parameters
    ----------
    scores
        Confidence per calibration item; higher means more confident. Ties are
        allowed (a threshold accepts every item with ``s >= lam``); NaN is not.
    losses
        Loss per item in [0, 1]: 0/1 for ``pvalue="binomial"``; any value in
        [0, 1] (for example ``1 - Dice``) for ``pvalue="hb"``.
    alpha, delta
        Target risk and the allowed probability of a failed certificate.
    grid
        Candidate thresholds. Default: the distinct calibration scores. The
        pre-registered primary passes :func:`deployment_grid` with
        ``start="top"``. An empty grid certifies nothing (``"empty_grid"``).
    min_accept
        Never certify a threshold that accepts fewer than this many calibration
        items. Its p-value is set to 1.
    min_accept_frac
        Same as a fraction of the calibration size ``n``: the effective minimum
        is ``max(min_accept, ceil(min_accept_frac * n))``. In ``[0, 1)``. In
        ``mode="one_per_cluster"`` ``n`` is the number of calibration volumes.
    pvalue
        ``"binomial"`` (exact, 0/1 loss) or ``"hb"`` (Hoeffding-Bentkus, bounded
        loss).
    procedure
        ``"fixed_sequence"`` (default), ``"bonferroni"`` or ``"uncorrected"``
        (invalid; ablation only).
    start
        ``"first_testable"`` (default): begin the sequence at the most selective
        threshold that accepts at least ``max(min_accept, n_min)`` items.
        ``"top"``: begin at the first grid element (classical fixed sequence).
    """
    alpha = float(alpha)
    delta = float(delta)
    _check_levels(alpha, delta)
    if int(min_accept) < 1:
        raise ValueError("min_accept must be >= 1")
    if not (0.0 <= float(min_accept_frac) < 1.0):
        raise ValueError(f"min_accept_frac must lie in [0, 1), got {min_accept_frac!r}")
    s = _as_scores(scores)
    loss = _as_losses(losses, s.size, binary=(pvalue == "binomial"))
    n = int(s.size)
    min_accept = max(int(min_accept), math.ceil(float(min_accept_frac) * n - 1e-9))

    if grid is None:
        g = np.unique(s)[::-1]
    else:
        g = np.unique(np.asarray(grid, dtype=np.float64).reshape(-1))[::-1]
        if np.isnan(g).any():
            raise ValueError("grid contains NaN")

    level = delta / max(g.size, 1) if procedure == "bonferroni" else delta
    if procedure not in ("fixed_sequence", "bonferroni", "uncorrected"):
        raise ValueError(f"unknown procedure {procedure!r}")
    if start not in ("first_testable", "top"):
        raise ValueError(f"unknown start {start!r}")
    n_min = min_calibration_n(alpha, level)

    n_acc, lsum = acceptance_counts(s, loss, g) if g.size else (
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.float64),
    )
    pv = _pvalues(pvalue, lsum, n_acc, alpha) if g.size else np.zeros(0)
    pv = np.where(n_acc >= min_accept, pv, 1.0)
    rejected = pv <= level

    def result(j: int | None, reason: str, n_tested: int) -> SelectiveCertificate:
        return SelectiveCertificate(
            threshold=None if j is None else float(g[j]),
            alpha=alpha,
            delta=delta,
            n_cal=n,
            n_accepted=0 if j is None else int(n_acc[j]),
            loss_sum=0.0 if j is None else float(lsum[j]),
            pvalue=float("nan") if j is None else float(pv[j]),
            pvalue_kind=pvalue,
            procedure=procedure,
            start=start,
            n_min=n_min,
            min_accept=min_accept,
            n_tested=n_tested,
            reason=reason,
            grid=g,
            n_accept_grid=n_acc,
            loss_sum_grid=lsum,
            pvalues=pv,
        )

    if n == 0:
        return result(None, "empty_calibration", 0)
    if g.size == 0:
        return result(None, "empty_grid", 0)

    testable = n_acc >= max(min_accept, n_min)

    if procedure == "fixed_sequence":
        if start == "first_testable":
            if not testable.any():
                return result(None, "too_few_accepted", 0)
            first = int(np.argmax(testable))
        else:
            first = 0
        seq = rejected[first:]
        n_rej = int(seq.size if seq.all() else np.argmin(seq))
        if n_rej == 0:
            reason = "not_rejected" if testable[first] else "too_few_accepted"
            return result(None, reason, 1)
        return result(first + n_rej - 1, "certified", min(n_rej + 1, seq.size))

    # Bonferroni / uncorrected: every grid point is tested.
    idx = np.flatnonzero(rejected)
    if idx.size == 0:
        return result(None, "not_rejected" if testable.any() else "too_few_accepted", g.size)
    return result(int(idx[-1]), "certified", g.size)


def ltt_selective_threshold(
    scores: ArrayLike,
    losses: ArrayLike,
    alpha: float,
    delta: float,
    grid: ArrayLike | None = None,
    min_accept: int = 1,
    **kwargs: object,
) -> float | None:
    """Least selective certified threshold (maximum coverage) or ``None``.

    Thin wrapper around :func:`ltt_certify` with the exact binomial p-value for a
    0/1 loss ``L = 1[Dice < tau]``. Accept ``s >= threshold``. Guarantee: with
    probability ``>= 1 - delta`` over the calibration draw,
    ``P(L = 1 | s >= threshold) <= alpha`` for an exchangeable test point.
    ``None`` means uncertifiable (abstain on everything).
    """
    return ltt_certify(
        scores, losses, alpha, delta, grid, min_accept, **kwargs  # type: ignore[arg-type]
    ).threshold


def ltt_selective_threshold_hb(
    scores: ArrayLike,
    losses: ArrayLike,
    alpha: float,
    delta: float,
    grid: ArrayLike | None = None,
    min_accept: int = 1,
    **kwargs: object,
) -> float | None:
    """As :func:`ltt_selective_threshold` for a bounded loss in [0, 1] (e.g.
    ``1 - Dice``), using the Hoeffding-Bentkus p-value. Guarantee:
    ``E[L | s >= threshold] <= alpha`` with probability ``>= 1 - delta``."""
    return ltt_certify(
        scores, losses, alpha, delta, grid, min_accept, pvalue="hb", **kwargs  # type: ignore[arg-type]
    ).threshold


# ---------------------------------------------------------------- CRC (joint risk)


@dataclass(frozen=True)
class JointRiskCertificate:
    """Conformal-risk-control threshold for the *joint* risk.

    Guarantee: ``E[L * 1{s >= threshold}] <= alpha`` in expectation over the
    calibration set and an exchangeable test point, i.e.
    ``P(answered and fail) <= alpha`` for a 0/1 loss. This is **not** the
    selective risk ``P(fail | answered)``. ``threshold=None`` means "answer
    nothing" (needed when ``B / (n + 1) > alpha``). ``n_accepted``,
    ``loss_sum`` and ``bound`` always describe exactly the calibration items
    that :meth:`accept` answers.
    """

    threshold: float | None
    alpha: float
    n_cal: int
    n_accepted: int
    loss_sum: float
    bound: float
    semantics: str = "joint: E[L * 1{s >= threshold}] <= alpha (marginal, not PAC)"

    @property
    def cal_coverage(self) -> float:
        return self.n_accepted / self.n_cal if self.n_cal else 0.0

    def accept(self, scores: ArrayLike) -> NDArray[np.bool_]:
        return apply_threshold(scores, self.threshold)


def crc_joint_threshold(
    scores: ArrayLike, losses: ArrayLike, alpha: float, B: float = 1.0
) -> JointRiskCertificate:
    """Conformal risk control for the joint loss ``l_i(lam) = L_i * 1{s_i > lam}``.

    CRC (Angelopoulos et al., arXiv:2208.02814, Thm. 1): for losses that are
    non-increasing and right-continuous in ``lam``, bounded by ``B`` and equal
    to 0 at ``lam = +inf``,

        lam_hat = inf{ lam : (n R_hat_n(lam) + B) / (n + 1) <= alpha }

    satisfies ``E[l_{n+1}(lam_hat)] <= alpha`` for exchangeable data. The
    strict inequality ``s > lam`` makes ``l_i`` right-continuous, so the
    infimum is attained at a calibration score ``c`` or at the least selective
    rule. It is returned in the library's ``s >= threshold`` convention as
    ``nextafter(c, +inf)``, which accepts exactly the floats ``> c``.

    Missing signals (``-inf`` from :func:`rgcal.signals.to_confidence`): the
    least selective candidate is "answer everything", ``threshold = -inf``,
    whose loss sum includes the ``-inf`` items. The next candidate is
    ``c = -inf``, returned as ``nextafter(-inf, +inf)`` (the most negative
    float), which answers every finite score and no ``-inf`` item. Formally
    this is CRC on the extended parameter set ``{"all"} U [-inf, +inf]``, whose
    losses stay monotone, so the guarantee is unchanged. The reported
    ``n_accepted``, ``loss_sum`` and ``bound`` always describe the rule that
    :meth:`JointRiskCertificate.accept` applies.

    Parameters
    ----------
    scores, losses
        Confidence (higher = more confident) and loss in ``[0, B]``.
    alpha
        Target joint risk.
    B
        Upper bound of the loss.
    """
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    s = _as_scores(scores)
    loss = np.asarray(losses, dtype=np.float64).reshape(-1)
    if loss.size != s.size:
        raise ValueError("scores and losses differ in length")
    if np.any(loss < 0) or np.any(loss > B) or not np.all(np.isfinite(loss)):
        raise ValueError(f"losses must lie in [0, {B}]")
    n = int(s.size)
    order = np.argsort(s, kind="stable")
    s_sorted = s[order]
    tail = np.concatenate((np.cumsum(loss[order][::-1])[::-1], [0.0]))  # sum of s_sorted[i:]
    # Candidate rules, least to most selective: answer everything (threshold
    # -inf, including -inf scores), then "accept s > c" for each distinct c.
    uniq = np.unique(s)
    first_in = np.concatenate(([0], np.searchsorted(s_sorted, uniq, side="right")))
    thresholds = np.concatenate(([-np.inf], np.nextafter(uniq, np.inf)))
    joint_sum = tail[first_in]
    bounds = (joint_sum + B) / (n + 1)
    ok = np.flatnonzero(bounds <= alpha)
    if ok.size == 0:
        return JointRiskCertificate(None, alpha, n, 0, 0.0, float(B / (n + 1)))
    j = int(ok[0])
    n_acc = int(n - first_in[j])
    thr: float | None = float(thresholds[j])
    if j > 0 and np.isposinf(uniq[j - 1]):
        thr = None  # "accept s > +inf" answers nothing; s >= inf would not
    return JointRiskCertificate(thr, alpha, n, n_acc, float(joint_sum[j]), float(bounds[j]))


# ------------------------------------------------------- Conformal alignment (FDR)


class SelectionResult(NamedTuple):
    """Output of :func:`conformal_alignment_select`."""

    selected: NDArray[np.bool_]
    pvalues: NDArray[np.float64]
    n_selected: int


def conformal_alignment_select(
    cal_scores: ArrayLike,
    cal_losses: ArrayLike,
    test_scores: ArrayLike,
    alpha: float,
) -> SelectionResult:
    """Select test queries with FDR control (Conformal Alignment).

    Gui, Jin & Ren (NeurIPS 2024), following Jin & Candès (2023): with
    conformal p-values

        p_j = (1 + #{i : L_i = 1, s_i >= s_j}) / (n + 1)

    for each test query ``j`` (null hypothesis: the query fails) and the
    Benjamini-Hochberg procedure at level ``alpha``, the selected set ``S``
    satisfies ``E[#{j in S : L_j = 1} / max(1, |S|)] <= alpha`` when
    calibration and test queries are exchangeable. Counting ties with ``>=``
    gives a conservative version of the randomised tie-breaking used in the
    papers (identical when scores have no ties).

    This is a *batch FDR* guarantee and differs from the PAC selective risk of
    :func:`ltt_certify`.
    """
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    cs = _as_scores(cal_scores)
    cl = _as_losses(cal_losses, cs.size, binary=True)
    ts = _as_scores(test_scores)
    n, m = cs.size, ts.size
    if m == 0:
        return SelectionResult(np.zeros(0, dtype=bool), np.zeros(0), 0)
    null_scores = np.sort(cs[cl == 1.0])
    n_ge = null_scores.size - np.searchsorted(null_scores, ts, side="left")
    pv = (1.0 + n_ge) / (n + 1.0)
    order = np.argsort(pv, kind="stable")
    crit = alpha * np.arange(1, m + 1) / m
    below = np.flatnonzero(pv[order] <= crit)
    if below.size == 0:
        return SelectionResult(np.zeros(m, dtype=bool), pv, 0)
    k = int(below[-1]) + 1
    selected = pv <= crit[k - 1]
    return SelectionResult(selected, pv, int(selected.sum()))
