""""What it would take" (plan Sec. 14.3; branches B and C, descriptive, method fixed in advance).

* :func:`w1_ceiling` - W1: the largest grid coverage at which the empirical (volume-weighted)
  selective risk of S_agree on all ``clean_MedReasoner`` volumes is <= alpha.
* :func:`w2_data_needed` - W2: calibration sets of n in {299, 600, 1,000, 2,000, 5,000} volumes
  resampled with replacement, certified with the Sec. 10.3 procedure against the empirical
  population as deployment; E[certified coverage], P[coverage > 0] and the smallest n reaching
  E >= 0.10 and >= 0.20. An extrapolation: the empirical distribution stands in for the
  population.
* :func:`w3_signal_needed` - W3: the binormal AUROC at which the planning simulation
  (``docs/power/power_ltt.py``, frozen), run at the observed base rate, gives E[coverage] >= 0.10
  at n_cal = 299.
* :func:`w4_cells` - W4: per cell, the feasibility minimum abstention ``(mu_g - alpha) / (1 -
  alpha)`` and P_fire (Sec. 11.3).
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from benchmark.items import PROJECT_ROOT
from rgcal.clusters import cluster_weights, encode
from rgcal.ltt import COVERAGE_LEVELS, coverage_grid, deployment_grid, ltt_certify
from rgcal.seeds import bootstrap_rng

from .plan import ALPHA, DELTA, PLAN_SEED, START_MULT, W2_SIZES

__all__ = ["empirical_risk_curve", "w1_ceiling", "w2_data_needed", "load_power_ltt", "w3_signal_needed",
           "w4_cells", "W2_REPLICATES", "W3_AUROCS"]

#: Calibration draws per n in W2 (not fixed by the plan; ``docs/amendments_pending/analysis.md``).
W2_REPLICATES: int = 500
#: AUROC grid scanned by W3.
W3_AUROCS: tuple[float, ...] = tuple(np.round(np.arange(0.55, 0.995, 0.01), 2))
POWER_LTT_PATH: Path = PROJECT_ROOT / "docs" / "power" / "power_ltt.py"


def empirical_risk_curve(conf: NDArray[np.float64], loss: NDArray[np.float64], clusters: NDArray[Any],
                         levels: NDArray[np.float64] = COVERAGE_LEVELS) -> pd.DataFrame:
    """Volume-weighted coverage grid of the whole population and the empirical selective risk at
    each threshold (the population is the deployment law: a volume, then an item)."""
    w = cluster_weights(clusters)
    lam = coverage_grid(conf, levels, w)
    rows = []
    for c, t in zip(levels, lam):
        acc = conf >= t if np.isfinite(t) else np.zeros(conf.size, dtype=bool)
        wa = float(w[acc].sum())
        rows.append({"coverage_level": float(c), "threshold": float(t), "coverage_cw": wa / float(w.sum()),
                     "risk_cw": float((w * loss)[acc].sum() / wa) if wa > 0 else np.nan})
    return pd.DataFrame(rows)


def w1_ceiling(conf: NDArray[np.float64], loss: NDArray[np.float64], clusters: NDArray[Any], *,
               alpha: float = ALPHA) -> dict[str, Any]:
    """W1: the largest ``c_j = j / 100`` whose empirical volume-weighted selective risk is
    <= alpha (0 if none: no amount of calibration data certifies (tau, alpha) with this signal).
    Also the observed base error ``p0_hat`` (volume-weighted ``P(Dice < tau)`` over every item,
    forced abstentions included; the base rate W3 uses)."""
    cur = empirical_risk_curve(conf, loss, clusters)
    ok = cur[cur["risk_cw"] <= alpha]
    c = float(ok["coverage_level"].max()) if len(ok) else 0.0
    real = float(ok.loc[ok["coverage_level"].idxmax(), "coverage_cw"]) if len(ok) else 0.0
    w = cluster_weights(clusters)
    e = np.asarray(loss, dtype=float)
    return {"alpha": float(alpha), "ceiling_coverage": c, "realised_coverage_at_ceiling": real,
            "base_error_cw": float((w * e).sum() / w.sum()),
            "risk_answering_every_masked_item": float(cur["risk_cw"].iloc[-1])}


def w2_data_needed(conf: NDArray[np.float64], loss: NDArray[np.float64], clusters: NDArray[Any], *,
                   sizes: Sequence[int] = W2_SIZES, alpha: float = ALPHA, delta: float = DELTA,
                   B: int = W2_REPLICATES, seed: int = PLAN_SEED) -> tuple[pd.DataFrame, dict[str, Any]]:
    """W2: for each n, ``B`` calibration sets of n volumes drawn with replacement from the
    population (draw ``b``: ``bootstrap_rng(seed, b)``), one uniform item per drawn volume,
    certified on the population's fixed grid started at ``j0(n)`` (Sec. 10.3); the true
    (volume-weighted) coverage of the certified threshold in the population."""
    s, e = np.asarray(conf, dtype=float), np.asarray(loss, dtype=float)
    codes, uniq = encode(clusters)
    n_vol = uniq.size
    w = cluster_weights(clusters)
    order = np.argsort(codes, kind="stable")
    sz = np.bincount(codes, minlength=n_vol)
    st = np.concatenate(([0], np.cumsum(sz)[:-1]))
    rows = []
    for n in sizes:
        grid, j0 = deployment_grid(s, int(n), alpha, delta, weights=w, mult=START_MULT)
        covs = np.zeros(int(B))
        for b in range(int(B)):
            rng = bootstrap_rng(seed, b)
            vols = rng.integers(0, n_vol, size=int(n))
            idx = order[st[vols] + np.floor(rng.random(vols.size) * sz[vols]).astype(np.int64)]
            cert = ltt_certify(s[idx], e[idx], alpha, delta, grid=grid, start="top", min_accept=1)
            if cert.threshold is not None:
                acc = s >= cert.threshold
                covs[b] = float(w[acc].sum() / w.sum())
        rows.append({"n_cal": int(n), "B": int(B), "E_coverage": float(covs.mean()), "P_coverage_pos": float((covs > 0).mean()),
                     "start_coverage": np.nan if j0 is None else float(COVERAGE_LEVELS[j0])})
    tab = pd.DataFrame(rows)

    def smallest(target: float) -> int | None:
        hit = tab[tab["E_coverage"] >= target]
        return int(hit["n_cal"].min()) if len(hit) else None

    return tab, {"smallest_n_E_ge_0.10": smallest(0.10), "smallest_n_E_ge_0.20": smallest(0.20),
                 "label": "extrapolation: the empirical distribution stands in for the population"}


def load_power_ltt(path: Path = POWER_LTT_PATH) -> ModuleType:
    """Import the frozen planning simulation ``docs/power/power_ltt.py`` (project code, hashed in
    the manifest) without running its ``main``."""
    name = "rg_frozen_power_ltt"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def w3_signal_needed(base_error: float, *, n_cal: int = 299, alpha: float = ALPHA, delta: float = DELTA,
                     target: float = 0.10, aurocs: Sequence[float] = W3_AUROCS, reps: int | None = None,
                     seed: int = PLAN_SEED) -> tuple[pd.DataFrame, dict[str, Any]]:
    """W3: E[certified coverage] of the planning simulation (binormal ROC, base rate
    ``base_error``, n_cal calibration units, the primary procedure with ``j0`` at ``1.5 m0``) over
    an AUROC grid, and the smallest AUROC reaching ``target``. Each AUROC uses
    ``default_rng(seed)`` (common random numbers) and ``power_ltt.N_REPS`` replicates."""
    P = load_power_ltt()
    reps = int(P.N_REPS if reps is None else reps)
    j0 = P.start_index(int(n_cal), alpha, delta, START_MULT)
    kmax = P.kmax_table(alpha, delta)
    rows = []
    for a in aurocs:
        sc = P.Scenario(float(base_error), float(a), "binormal")
        thr, risk = P.population_curve(sc)
        n_ans, k_err = P.simulate_counts(sc, int(n_cal), reps, thr, np.random.default_rng(seed))
        sel = P.fixed_sequence(n_ans, k_err, kmax, j0)
        cov = np.where(sel >= 0, P.COVERAGE_GRID[np.maximum(sel, 0)], 0.0)
        rows.append({"auroc": float(a), "E_coverage": float(cov.mean()), "P_coverage_pos": float((cov > 0).mean()),
                     "oracle_coverage": P.oracle_coverage(risk, alpha)})
    tab = pd.DataFrame(rows)
    hit = tab[tab["E_coverage"] >= target]
    return tab, {"base_error": float(base_error), "n_cal": int(n_cal), "target": target, "reps": reps,
                 "auroc_needed": float(hit["auroc"].min()) if len(hit) else None}


def w4_cells(h5_table: pd.DataFrame) -> pd.DataFrame:
    """W4 (Sec. 14.3): per cell, the feasibility minimum abstention and P_fire, from :func:`analysis.pillar3.h5`."""
    cols = [c for c in ("cell", "base_error_cw", "min_abstention", "mondrian_P_fire", "mondrian_coverage_cw",
                        "uncertifiable", "n_cal_units") if c in h5_table.columns]
    return h5_table[cols].copy()
