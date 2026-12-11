"""Guarantees with different semantics in the split study (analysis plan, Sec. 10.10).

The plan reports, in every branch, two certificates that promise less than the
primary selective-risk certificate and so certify more ("weaker guarantees"
box, Sec. 14.1 branch C, Sec. 15). They are never called "the guarantee" and
never enter the decision tree. :func:`evaluate_weaker_guarantees` runs both on
the **same splits and the same calibration units** as the pooled
one-item-per-volume LTT study of :func:`rgcal.evaluate.evaluate_splits` (same
``seed``, ``R``, ``cal_frac``, ``stratify``, ``rounding`` and ``split_on``):

* **CRC joint risk** (:func:`rgcal.ltt.crc_joint_threshold`, ``B = 1``):
  ``lam_J`` is the least selective rule with ``(sum_cal 1{answered, Dice <
  tau} + 1) / (n_cal + 1) <= alpha_J``, for ``alpha_J in {0.05, 0.10}``.
  Guarantee: ``E[P(answer and Dice < tau)] <= alpha_J``, in expectation over
  the calibration draw; a joint, marginal-in-expectation bound that says
  nothing directly about answered queries. Reported per split: coverage, the
  realised joint risk (the guaranteed quantity), the realised selective risk
  (no guarantee), and the random-abstention baseline coverage ``alpha_J /
  p0_hat`` that a useless signal reaches.
* **Conformal Alignment FDR** (:func:`rgcal.ltt.conformal_alignment_select`):
  conformal p-values with null "Dice < tau" and Benjamini-Hochberg at level
  0.20, applied to a test batch of one item per deployment volume (so test
  and calibration units are exchangeable). Guarantee: ``E[FDP] <= 0.20``, in
  expectation over calibration and test batch, with the test scores used at
  selection time. Reported per split: the fraction of the batch selected and
  the realised false discovery proportion.

Random-signal baseline. Besides the plan's formula ``min(1, alpha_J /
p0_hat)`` (``random_baseline_coverage``; ``p0_hat`` is the deployment half's
volume-weighted error rate ``base_error_cw``), both methods are also run in
every split with a **random signal** (``random_*`` columns): i.i.d.
``Uniform(0, 1)`` scores on the same calibration units, deployment items and
test batch, with forced abstentions kept at ``-inf``. This is what a useless
signal certifies under exactly the same procedure (a random signal is never
missing, so only the ``forced`` items keep ``-inf``).

Forced abstentions. An item without a non-empty greedy mask (plan Sec. 6.2;
``forced``, by default the items with score ``-inf``) is never answered by
the deployed rule. Its score is ``-inf``.

* CRC answers ``rule & (s > -inf)``. Removing answered items lowers the
  joint risk whatever their loss, so the guarantee is unchanged (the "answer
  everything" candidate counts the losses of the ``-inf`` items, which is
  conservative).
* Conformal Alignment drops the forced abstentions from Benjamini-Hochberg's
  selection. Dropping ``d`` selected items that fail can only lower the FDP,
  ``(V - d) / (|S| - d) <= V / |S|``; dropping items that succeed raises it.
  The guarantee is therefore unchanged only because forced abstentions fail
  (the plan's scorer gives an item without a mask Dice 0); a warning is issued
  when one does not.
* A missing signal is not a forced abstention.
  :func:`rgcal.signals.to_confidence` also maps NaN to ``-inf``, on items
  that have a mask and may succeed, so a caller with such scores passes
  ``forced`` (:func:`rgcal.analysis.analyze` passes its
  ``forced_abstention`` column). Conformal Alignment keeps
  Benjamini-Hochberg's selection of these items: they have the largest
  p-value and are selected only when the whole batch is. CRC still never
  answers them.

Seeds. Split ``r`` uses ``default_rng(seed + r)`` (:mod:`rgcal.seeds`) in
this order: the volume split, the one-item-per-calibration-volume draw (the
pooled LTT certificate's units), the Conformal Alignment test batch, and
finally the random-signal scores, so the first two are identical to the
pooled ``one_per_cluster`` LTT study's.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .clusters import Rounding, cluster_split, cluster_weights, one_per_cluster
from .evaluate import _n_clusters, _prep, _split_labels
from .ltt import conformal_alignment_select, crc_joint_threshold
from .seeds import PLAN_SEED, split_rng

__all__ = [
    "PLAN_CRC_ALPHAS",
    "PLAN_CA_LEVEL",
    "CRC_SEMANTICS",
    "CA_SEMANTICS",
    "evaluate_weaker_guarantees",
    "summarize_weaker_guarantees",
]

#: Pre-registered CRC joint-risk levels ``alpha_J`` (Sec. 10.10).
PLAN_CRC_ALPHAS: tuple[float, ...] = (0.05, 0.10)
#: Pre-registered Conformal Alignment FDR level (Sec. 10.10).
PLAN_CA_LEVEL: float = 0.20
CRC_SEMANTICS: str = "E[P(answer and Dice < tau)] <= level, in expectation over the calibration draw (not selective, not PAC)"
CA_SEMANTICS: str = "E[FDP among selected] <= level, in expectation over calibration and test batch (batch FDR, not PAC)"


def _weighted(acc: NDArray[np.bool_], loss: NDArray[np.float64],
              w: NDArray[np.float64]) -> tuple[float, float, float]:
    """``(coverage, joint_risk, selective_risk)`` of an acceptance mask under weights ``w``."""
    total = float(w.sum())
    if total <= 0.0:
        return float("nan"), float("nan"), float("nan")
    wa = float(w[acc].sum())
    err = float((w * loss)[acc].sum())
    return wa / total, err / total, (err / wa if wa > 0 else float("nan"))


def _random_baseline(level: float, base_error: float) -> float:
    """Plan Sec. 10.10: coverage ``min(1, level / p0)`` at which random abstention
    has joint risk ``level`` (1 when nothing fails; NaN when ``p0`` is unknown)."""
    if not np.isfinite(base_error):
        return float("nan")
    return 1.0 if base_error <= 0.0 else min(1.0, level / base_error)


def evaluate_weaker_guarantees(
    scores: ArrayLike,
    losses: ArrayLike,
    clusters: ArrayLike,
    groups: ArrayLike | None = None,
    *,
    forced: ArrayLike | None = None,
    crc_alphas: Sequence[float] = PLAN_CRC_ALPHAS,
    ca_level: float | None = PLAN_CA_LEVEL,
    R: int = 200,
    cal_frac: float = 0.5,
    seed: int = PLAN_SEED,
    stratify: bool = True,
    rounding: Rounding = "random",
    split_on: ArrayLike | None = None,
    random_signal: bool = True,
) -> pd.DataFrame:
    """CRC joint risk and Conformal Alignment FDR per split (plan Sec. 10.10).

    Parameters
    ----------
    scores
        Confidence per item (higher = more confident); ``-inf`` for forced
        abstentions (no non-empty greedy mask) and, unless ``forced`` is
        given, only for them. NaN is not allowed.
    losses
        ``1{Dice < tau}`` per item (0/1).
    clusters, groups
        Volume and group6 label per item; the split is stratified by
        ``groups`` when ``stratify``.
    forced
        Boolean per item: forced abstention (no non-empty greedy mask, plan
        Sec. 6.2). Default ``None``: the items with score ``-inf``. Pass it
        when ``-inf`` also marks missing signals (module docstring). Forced
        items get score ``-inf``.
    crc_alphas, ca_level
        CRC joint-risk levels and the Conformal Alignment FDR level (plan:
        ``(0.05, 0.10)`` and ``0.20``). ``ca_level=None`` skips Conformal
        Alignment; an empty ``crc_alphas`` skips CRC.
    R, cal_frac, seed, stratify, rounding, split_on
        As in :func:`rgcal.evaluate.evaluate_splits`; with equal values the
        splits and the calibration units are those of its pooled
        ``mode="one_per_cluster"`` study (plan Sec. 10.2: ``rounding="floor"``,
        ``R = 200``, ``seed = 20261104``).
    random_signal
        Also run both methods with a ``Uniform(0, 1)`` signal (``random_*``
        columns; module docstring).

    Returns
    -------
    One row per split, method (``"crc_joint"`` or ``"conformal_alignment"``)
    and level, with columns ``split, method, level, guarantee, n_cal_items,
    n_cal_volumes, n_cal_used, n_test_items, n_test_volumes, base_error,
    base_error_cal, base_error_cw, threshold, n_cal_accepted, cal_bound,
    n_test, n_accepted, coverage, coverage_cw, joint_risk, joint_risk_cw,
    risk, risk_cw, fdp, random_n_accepted, random_coverage, random_coverage_cw,
    random_joint_risk_cw, random_risk_cw, random_fdp,
    random_baseline_coverage``.

    * CRC rows: the deployment half is all items of the deployment volumes;
      ``*_cw`` columns weight every deployment volume 1 (items ``1 / n_v``,
      the law the one-per-volume calibration refers to). ``joint_risk_cw``
      is the guaranteed quantity; ``risk``/``risk_cw`` (selective risk among
      answered) carry no guarantee. ``cal_bound`` is the chosen rule's
      ``(errors + 1) / (n_cal + 1)``; ``threshold`` NaN means "answer
      nothing". ``random_baseline_coverage = min(1, level / base_error_cw)``.
    * Conformal Alignment rows: ``n_test`` is the batch size (one item per
      deployment volume), ``n_accepted`` the items selected by
      Benjamini-Hochberg less the forced abstentions, ``coverage =
      coverage_cw`` the fraction selected, ``fdp`` the realised false
      discovery proportion (0 when nothing is
      selected; the FDR is its mean over splits), ``risk = risk_cw`` the
      same proportion but NaN when nothing is selected, ``joint_risk``
      errors selected per batch item. ``threshold``, ``cal_bound`` and
      ``random_baseline_coverage`` are NaN.

    ``base_error`` / ``base_error_cw`` are the deployment half's error rate
    (item- and volume-weighted) and ``base_error_cal`` that of the
    calibration units.
    """
    s, loss, cl, g = _prep(scores, losses, clusters, groups)
    if not np.all((loss == 0.0) | (loss == 1.0)):
        raise ValueError("losses must be 0/1 (1{Dice < tau})")
    if forced is None:
        off = s == -np.inf
    else:
        off = np.asarray(forced, dtype=bool).reshape(-1)
        if off.size != s.size:
            raise ValueError("forced must have one entry per item")
        s = np.where(off, -np.inf, s)
    if (off & (loss == 0.0)).any():
        warnings.warn(f"{int((off & (loss == 0.0)).sum())} forced abstention(s) have Dice >= tau; Conformal "
                      "Alignment drops them from its selection, so its FDR bound no longer holds exactly "
                      "(module docstring)", stacklevel=2)
    alphas = [float(a) for a in crc_alphas]
    for a in alphas + ([] if ca_level is None else [float(ca_level)]):
        if not (0.0 < a < 1.0):
            raise ValueError(f"levels must lie in (0, 1), got {a!r}")
    strata = g if (stratify and g is not None) else None
    labels = _split_labels(cl, split_on)
    nan = float("nan")
    rows: list[dict[str, Any]] = []
    for r in range(int(R)):
        rng = split_rng(seed, r)
        cal, test = cluster_split(labels, cal_frac, rng, stratify=strata, rounding=rounding)
        units = cal[one_per_cluster(cl[cal], rng)]  # = the pooled one_per_cluster LTT certificate's units
        batch_pos = one_per_cluster(cl[test], rng)  # CA test batch: one item per deployment volume
        rand_cal = rand_test = None
        if random_signal:
            rand_cal = np.where(off[units], -np.inf, rng.random(units.size))
            rand_test = np.where(off[test], -np.inf, rng.random(test.size))
        s_t, l_t = s[test], loss[test]
        live = s_t > -np.inf
        w = cluster_weights(cl[test]) if test.size else np.zeros(0)
        base_cw = float((w * l_t).sum() / w.sum()) if test.size else nan
        common = {
            "split": r,
            "n_cal_items": int(cal.size),
            "n_cal_volumes": _n_clusters(cl[cal]),
            "n_cal_used": int(units.size),
            "n_test_items": int(test.size),
            "n_test_volumes": _n_clusters(cl[test]),
            "base_error": float(l_t.mean()) if test.size else nan,
            "base_error_cal": float(loss[units].mean()) if units.size else nan,
            "base_error_cw": base_cw,
        }
        ones = np.ones(test.size)
        for a in alphas:
            cert = crc_joint_threshold(s[units], loss[units], a, B=1.0)
            acc = cert.accept(s_t) & live
            cov, joint, risk = _weighted(acc, l_t, ones)
            cov_cw, joint_cw, risk_cw = _weighted(acc, l_t, w)
            row = {
                **common, "method": "crc_joint", "level": a, "guarantee": CRC_SEMANTICS,
                "threshold": nan if cert.threshold is None else float(cert.threshold),
                "n_cal_accepted": cert.n_accepted, "cal_bound": cert.bound,
                "n_test": int(test.size), "n_accepted": int(acc.sum()),
                "coverage": cov, "coverage_cw": cov_cw, "joint_risk": joint, "joint_risk_cw": joint_cw,
                "risk": risk, "risk_cw": risk_cw, "fdp": nan,
                "random_baseline_coverage": _random_baseline(a, base_cw),
            }
            if rand_cal is not None and rand_test is not None:
                rc = crc_joint_threshold(rand_cal, loss[units], a, B=1.0)
                r_acc = rc.accept(rand_test) & (rand_test > -np.inf)
                r_cov_cw, r_joint_cw, r_risk_cw = _weighted(r_acc, l_t, w)
                row.update(random_n_accepted=int(r_acc.sum()), random_coverage=float(r_acc.mean()) if r_acc.size
                           else nan, random_coverage_cw=r_cov_cw, random_joint_risk_cw=r_joint_cw,
                           random_risk_cw=r_risk_cw, random_fdp=nan)
            rows.append(row)
        if ca_level is not None:
            batch = test[batch_pos]
            s_b, l_b, keep_b = s[batch], loss[batch], ~off[batch]
            m = int(batch.size)
            # BH's selection less the forced abstentions (which fail); missing-signal items are kept
            sel = conformal_alignment_select(s[units], loss[units], s_b, ca_level).selected & keep_b
            n_sel, n_err = int(sel.sum()), int(l_b[sel].sum())
            frac = n_sel / m if m else nan
            row = {
                **common, "method": "conformal_alignment", "level": float(ca_level), "guarantee": CA_SEMANTICS,
                "threshold": nan, "n_cal_accepted": np.nan, "cal_bound": nan,
                "n_test": m, "n_accepted": n_sel, "coverage": frac, "coverage_cw": frac,
                "joint_risk": n_err / m if m else nan, "joint_risk_cw": n_err / m if m else nan,
                "risk": n_err / n_sel if n_sel else nan, "risk_cw": n_err / n_sel if n_sel else nan,
                "fdp": n_err / max(n_sel, 1), "random_baseline_coverage": nan,
            }
            if rand_cal is not None and rand_test is not None:
                r_b = rand_test[batch_pos]
                r_sel = conformal_alignment_select(rand_cal, loss[units], r_b, ca_level).selected & keep_b
                r_n, r_err = int(r_sel.sum()), int(l_b[r_sel].sum())
                row.update(random_n_accepted=r_n, random_coverage=r_n / m if m else nan,
                           random_coverage_cw=r_n / m if m else nan,
                           random_joint_risk_cw=r_err / m if m else nan,
                           random_risk_cw=r_err / r_n if r_n else nan, random_fdp=r_err / max(r_n, 1))
            rows.append(row)
    cols = ["split", "method", "level", "guarantee", "n_cal_items", "n_cal_volumes", "n_cal_used", "n_test_items",
            "n_test_volumes", "base_error", "base_error_cal", "base_error_cw", "threshold", "n_cal_accepted",
            "cal_bound", "n_test", "n_accepted", "coverage", "coverage_cw", "joint_risk", "joint_risk_cw", "risk",
            "risk_cw", "fdp", "random_n_accepted", "random_coverage", "random_coverage_cw", "random_joint_risk_cw",
            "random_risk_cw", "random_fdp", "random_baseline_coverage"]
    df = pd.DataFrame(rows)
    return df.reindex(columns=cols)


def summarize_weaker_guarantees(df: pd.DataFrame, by: Sequence[str] | None = None) -> pd.DataFrame:
    """Aggregate :func:`evaluate_weaker_guarantees` rows over splits.

    Columns per ``by`` cell (default: the identity columns present among
    ``run_id, model, signal, tau, method, level``): ``R``,
    ``coverage_cw_mean``, ``coverage_mean``, ``p_pos`` (fraction of splits
    answering anything), ``joint_risk_cw_mean`` (CRC: the guaranteed
    quantity's realised mean), ``risk_cw_mean`` (mean over splits that
    answered; no guarantee for CRC), ``fdp_mean`` (Conformal Alignment: the
    realised FDR), ``random_coverage_cw_mean``, ``random_fdp_mean``,
    ``random_baseline_coverage_mean``, ``base_error_cw_mean`` and
    ``n_cal_used_mean``.
    """
    if by is None:
        by = [c for c in ("run_id", "model", "signal", "tau", "method", "level") if c in df.columns]
    work = df.copy()
    work["answered"] = (work["n_accepted"] > 0).astype(float)
    spec: dict[str, tuple[str, Any]] = {
        "R": ("split", "size"),
        "coverage_cw_mean": ("coverage_cw", "mean"),
        "coverage_mean": ("coverage", "mean"),
        "p_pos": ("answered", "mean"),
        "joint_risk_cw_mean": ("joint_risk_cw", "mean"),
        "risk_cw_mean": ("risk_cw", "mean"),
        "fdp_mean": ("fdp", "mean"),
        "random_coverage_cw_mean": ("random_coverage_cw", "mean"),
        "random_fdp_mean": ("random_fdp", "mean"),
        "random_baseline_coverage_mean": ("random_baseline_coverage", "mean"),
        "base_error_cw_mean": ("base_error_cw", "mean"),
        "n_cal_used_mean": ("n_cal_used", "mean"),
    }
    spec = {k: v for k, v in spec.items() if v[0] in work.columns}
    for col in {v[0] for v in spec.values()} - {"split"}:
        work[col] = work[col].astype(float)
    return work.groupby(list(by), sort=False, dropna=False).agg(**spec).reset_index()
