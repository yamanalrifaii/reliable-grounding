"""Finite-sample checks behind H3, the stratified calibration draw, and H5/H6 power.

Companion to ``power_ltt.py`` (same score model, same fixed-sequence LTT, same
start rule). Three experiments, all pre-registered in docs/analysis_plan.md:

A. **H3 reference distribution** (plan S10.9). The H3 statistic v_hat is the
   fraction of R = 200 overlapping volume-level splits of *one fixed dataset*
   whose deployment-half realised selective risk exceeds alpha. Its spread
   across datasets is not the per-draw violation rate that ``power_ltt.py``
   reports. Here each replicate is a whole simulated dataset with the
   clean_MedReasoner cell structure (one unit per volume); the 200-split
   procedure (stratified 50/50 split, one item per calibration volume,
   thresholds from the deployment half's label-free scores, fixed-sequence LTT)
   runs on it exactly as planned, giving the null distribution of v_hat under
   exchangeable volumes. One unit per volume is the fully within-volume-
   correlated extreme, so the deployment half is as noisy as it can be and the
   reference is wide (conservative for declaring a violation).
B. **Stratified fixed-count calibration** (plan S10.3). The plan draws exactly
   floor(G_c / 2) calibration volumes per cell, which is not an i.i.d. draw
   from the volume-uniform population. Cells get different error rates, score
   offsets and AUROCs; the true violation rate P(R(lambda_hat) > alpha) of the
   stratified draw is compared with an i.i.d. draw of the same size.
C. **Approximate power of H5/H6** per cell (normal approximation): effective
   sample = answered volumes of the cell, c * G_c.

Usage::

    .venv/bin/python -I docs/power/validity_sim.py \
        --cells docs/power/outputs/cell_counts.csv --out docs/power/outputs
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))  # power_ltt sits next to this file (-I drops it)
import power_ltt as P  # noqa: E402

SEED: int = 20261104 + 7
CELLS: list[str] = ["CT", "MRI", "XR+MG", "ENDO+DERM+FUNDUS+OCT", "PATH", "US"]
SUBSET: str = "clean_MedReasoner"
N_DATASETS: int = 200   # experiment A: simulated datasets per configuration
N_SPLITS: int = 200     # experiment A: R, as in the plan
N_REPS_B: int = 4000    # experiment B: calibration draws per configuration
ALPHAS: list[float] = [0.20, 0.25, 0.30]
DELTA: float = 0.10


# ----------------------------------------------------------------------------- shared helpers
def cell_groups(cells: pd.DataFrame, subset: str = SUBSET) -> np.ndarray:
    """Volume groups per cell (CELLS order) for a subset."""
    part = cells[cells["subset"] == subset].set_index("cell")
    return np.array([int(part.loc[c, "groups"]) for c in CELLS])


def draw_units(sc: P.Scenario, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(score, err) for n exchangeable units under a power_ltt scenario."""
    err = rng.random(n) < sc.p0
    confident = rng.random(n) < sc.u
    z = rng.standard_normal(n)
    s = np.where(err & ~confident, sc.sigma_err * z, sc.d + z)
    return s, err


# ----------------------------------------------------------------------------- A. H3 reference
def stratified_cal_mask(cell_of: np.ndarray, groups: np.ndarray, reps: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Boolean (reps, N): True for the floor(G_c/2) calibration units drawn per cell in each split."""
    n = cell_of.size
    mask = np.zeros((reps, n), dtype=bool)
    for c, g in enumerate(groups):
        idx = np.nonzero(cell_of == c)[0]
        keys = rng.random((reps, idx.size))
        pick = np.argsort(keys, axis=1)[:, : g // 2]
        rows = np.repeat(np.arange(reps), pick.shape[1])
        mask[rows, idx[pick].ravel()] = True
    return mask


def one_dataset(sc: P.Scenario, groups: np.ndarray, mult: float, rng: np.random.Generator
                ) -> dict[float, tuple[float, float, float]]:
    """Run the plan's R-split procedure on one simulated dataset.

    Returns alpha -> (v_hat, mean realised coverage, mean realised risk over splits that answered).
    """
    cell_of = np.repeat(np.arange(len(groups)), groups)
    s, err = draw_units(sc, cell_of.size, rng)
    cal = stratified_cal_mask(cell_of, groups, N_SPLITS, rng)
    n_cal = int(cal[0].sum())
    n_dep = cell_of.size - n_cal
    order = np.argsort(cal, axis=1, kind="stable")          # deployment units first, then calibration
    s_split, e_split = s[order], err[order]
    s_dep, e_dep = s_split[:, :n_dep], e_split[:, :n_dep]
    s_cal, e_cal = s_split[:, n_dep:], e_split[:, n_dep:]
    # Grid: lambda_j = k_j-th largest deployment score, k_j = ceil(c_j * n_dep); lambda_J answers all.
    dep_desc = -np.sort(-s_dep, axis=1)
    k = np.ceil(np.round(P.COVERAGE_GRID * n_dep, 9)).astype(int)
    lam = dep_desc[:, k - 1]
    lam[:, -1] = -np.inf
    ans = s_cal[:, None, :] >= lam[:, :, None]                # (R, J, n_cal)
    n_ans = ans.sum(axis=2)
    k_err = (ans & e_cal[:, None, :]).sum(axis=2)
    out: dict[float, tuple[float, float, float]] = {}
    for alpha in ALPHAS:
        sel = P.fixed_sequence(n_ans, k_err, P.kmax_table(alpha, DELTA),
                               P.start_index(n_cal, alpha, DELTA, mult))
        lam_sel = np.where(sel >= 0, lam[np.arange(N_SPLITS), np.maximum(sel, 0)], np.inf)
        a = s_dep >= lam_sel[:, None]
        na = a.sum(axis=1)
        ke = (a & e_dep).sum(axis=1)
        risk = np.where(na > 0, ke / np.maximum(na, 1), 0.0)
        viol = (na > 0) & (risk > alpha)
        mean_risk = float(risk[na > 0].mean()) if (na > 0).any() else float("nan")
        out[alpha] = (float(viol.mean()), float((na / n_dep).mean()), mean_risk)
    return out


def run_h3_reference(groups: np.ndarray, mult: float, rng: np.random.Generator) -> pd.DataFrame:
    """Null distribution of v_hat across simulated datasets."""
    configs = [(0.55, 0.80, "binormal"), (0.55, 0.85, "binormal"), (0.55, 0.90, "binormal"),
               (0.65, 0.90, "binormal"), (0.50, 0.85, "binormal"), (0.55, 0.90, "confident_errors"),
               (0.55, 0.75, "light_tailed_errors"), (0.55, 0.85, "light_tailed_errors")]
    rows: list[dict[str, object]] = []
    for p0, auc, shape in configs:
        sc = P.Scenario(p0, auc, shape)
        res = [one_dataset(sc, groups, mult, rng) for _ in range(N_DATASETS)]
        for alpha in ALPHAS:
            v = np.array([r[alpha][0] for r in res])
            cov = np.array([r[alpha][1] for r in res])
            rk = np.array([r[alpha][2] for r in res])
            rows.append({"p0": p0, "auroc": auc, "shape": shape, "alpha": alpha, "delta": DELTA,
                         "n_units": int(groups.sum()), "n_cal": int((groups // 2).sum()),
                         "mean_cov": float(cov.mean()), "mean_v": float(v.mean()),
                         "q50_v": float(np.quantile(v, 0.50)), "q90_v": float(np.quantile(v, 0.90)),
                         "q95_v": float(np.quantile(v, 0.95)), "q99_v": float(np.quantile(v, 0.99)),
                         "max_v": float(v.max()), "mean_realised_risk": float(np.nanmean(rk))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- B. stratified draw
@dataclass(frozen=True)
class CellLaw:
    """Per-cell score law: errors N(m, 1), correct N(m + d, 1); d from the cell's AUROC (binormal)."""

    p0: float
    auroc: float
    offset: float

    @property
    def d(self) -> float:
        return math.sqrt(2.0) * float(stats.norm.ppf(self.auroc))


def mixture_curve(laws: list[CellLaw], w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Population thresholds for coverage c_j and selective risk at each (volume-uniform mixture)."""
    lo = min(l.offset for l in laws) - 10.0
    hi = max(l.offset + l.d for l in laws) + 10.0
    t = np.linspace(lo, hi, 60001)
    cov = np.zeros_like(t)
    err_mass = np.zeros_like(t)
    for wc, l in zip(w, laws):
        sf_e = stats.norm.sf(t - l.offset)
        sf_o = stats.norm.sf(t - l.offset - l.d)
        cov += wc * (l.p0 * sf_e + (1 - l.p0) * sf_o)
        err_mass += wc * l.p0 * sf_e
    thr = np.interp(P.COVERAGE_GRID, cov[::-1], t[::-1])
    thr[-1] = -np.inf
    risk = np.interp(P.COVERAGE_GRID, cov[::-1], err_mass[::-1]) / P.COVERAGE_GRID
    risk[-1] = float(np.dot(w, [l.p0 for l in laws]))
    return thr, risk


def counts_for(laws: list[CellLaw], n_per_cell: np.ndarray, thr: np.ndarray,
               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Answered and error counts (reps, J) for per-replicate cell sizes n_per_cell (reps, C)."""
    reps = n_per_cell.shape[0]
    asc = thr[::-1]
    tot = np.zeros((reps, P.J + 1))
    errs = np.zeros((reps, P.J + 1))
    for c, l in enumerate(laws):
        m = int(n_per_cell[:, c].max())
        if m == 0:
            continue
        valid = np.arange(m)[None, :] < n_per_cell[:, c][:, None]
        err = rng.random((reps, m)) < l.p0
        s = l.offset + np.where(err, 0.0, l.d) + rng.standard_normal((reps, m))
        first = P.J - np.searchsorted(asc, s, side="right")
        first = np.where(valid, first, P.J)                    # padding never answers
        offs = (np.arange(reps)[:, None] * (P.J + 1) + first).ravel()
        tot += np.bincount(offs, weights=valid.ravel(), minlength=reps * (P.J + 1)).reshape(reps, P.J + 1)
        errs += np.bincount(offs, weights=(err & valid).ravel(),
                            minlength=reps * (P.J + 1)).reshape(reps, P.J + 1)
    return np.cumsum(tot[:, :P.J], axis=1).astype(np.int64), np.cumsum(errs[:, :P.J], axis=1).astype(np.int64)


def run_stratified(groups: np.ndarray, mult: float, rng: np.random.Generator) -> pd.DataFrame:
    """True violation rate of the stratified fixed-count draw vs an i.i.d. draw of the same size."""
    w = groups / groups.sum()
    n_strat = groups // 2
    n_total = int(n_strat.sum())
    odd = (groups % 2 == 1)
    scen: dict[str, list[CellLaw]] = {
        "homogeneous": [CellLaw(0.55, 0.85, 0.0)] * 6,
        "heterogeneous rates": [CellLaw(p, a, 0.0) for p, a in
                                zip([0.45, 0.50, 0.60, 0.55, 0.75, 0.70], [0.85, 0.85, 0.80, 0.80, 0.75, 0.75])],
        "rates + confident high-risk cells": [CellLaw(p, a, o) for p, a, o in
                                              zip([0.45, 0.50, 0.60, 0.55, 0.75, 0.70],
                                                  [0.85, 0.85, 0.80, 0.80, 0.75, 0.75],
                                                  [0, 0, 0, 0, 0.5, 0.5])],
        "adversarial: odd-G cells high-risk": [CellLaw(0.70 if o else 0.45, 0.80, 0.5 if o else 0.0)
                                               for o in odd],
    }
    rows: list[dict[str, object]] = []
    for name, laws in scen.items():
        thr, risk = mixture_curve(laws, w)
        designs = {
            "stratified floor(G_c/2)": np.tile(n_strat, (N_REPS_B, 1)),
            "iid (same total)": rng.multinomial(n_total, w, size=N_REPS_B),
        }
        for dname, npc in designs.items():
            n_ans, k_err = counts_for(laws, npc, thr, rng)
            for alpha in ALPHAS:
                sel = P.fixed_sequence(n_ans, k_err, P.kmax_table(alpha, DELTA),
                                       P.start_index(n_total, alpha, DELTA, mult))
                cov = np.where(sel >= 0, P.COVERAGE_GRID[np.maximum(sel, 0)], 0.0)
                r = np.where(sel >= 0, risk[np.maximum(sel, 0)], 0.0)
                viol = float((r > alpha).mean())
                rows.append({"scenario": name, "design": dname, "alpha": alpha, "delta": DELTA,
                             "n_cal": n_total, "mean_cov": float(cov.mean()), "true_viol": viol,
                             "z_vs_delta": (viol - DELTA) / math.sqrt(DELTA * (1 - DELTA) / N_REPS_B)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- C. H5/H6 power
def run_cell_power(groups: np.ndarray) -> pd.DataFrame:
    """Normal-approximation power of the one-sided per-cell excess-risk test."""
    rows: list[dict[str, object]] = []
    alpha = 0.20
    for c, g in zip(CELLS, groups):
        for cov in [0.20, 0.40]:
            n_eff = cov * g
            for delta_ex in [0.10, 0.20]:
                r = alpha + delta_ex
                se = math.sqrt(r * (1 - r) / n_eff)
                row: dict[str, object] = {"cell": c, "groups": int(g), "deploy_volumes": int(g - g // 2),
                                          "coverage": cov, "answered_volumes": round(n_eff, 1),
                                          "excess": delta_ex}
                for lvl, name in [(0.05 / 6, "power_holm_first"), (0.05, "power_unadjusted")]:
                    row[name] = float(stats.norm.cdf(delta_ex / se - stats.norm.ppf(1 - lvl)))
                rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report
def write_report(h3: pd.DataFrame, strat: pd.DataFrame, pw: pd.DataFrame, groups: np.ndarray,
                 mult: float, out: Path) -> None:
    L: list[str] = ["# Finite-sample validity checks (H3 reference, stratified draw, H5/H6 power)", "",
                    f"Seed {SEED}; start multiplier {mult:g} (from power_design.csv); delta = {DELTA}; "
                    f"population = {SUBSET} cell structure (groups per cell "
                    + ", ".join(f"{c} {g}" for c, g in zip(CELLS, groups)) + ").", ""]
    L += ["## I. H3 reference: null distribution of v_hat (fraction of R = 200 splits of one dataset "
          "whose realised selective risk exceeds alpha)", "",
          f"{N_DATASETS} simulated datasets per row, one unit per volume (widest case).", "",
          "| p0 | AUROC | shape | alpha | mean cov | mean v | median v | q90 v | q95 v | q99 v | max v |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in h3.itertuples():
        L.append(f"| {r.p0:.2f} | {r.auroc:.2f} | {r.shape} | {r.alpha:.2f} | {r.mean_cov:.3f} | {r.mean_v:.3f} | "
                 f"{r.q50_v:.3f} | {r.q90_v:.3f} | {r.q95_v:.3f} | {r.q99_v:.3f} | {r.max_v:.3f} |")
    ok = h3[h3["mean_cov"] >= 0.05]
    t_valid = float(ok["q95_v"].max()) if len(ok) else float("nan")
    t_viol = float(ok["q99_v"].max()) if len(ok) else float("nan")
    L += ["", f"Rows with mean coverage >= 0.05: {len(ok)}. Largest 95th percentile of v_hat: **{t_valid:.3f}**; "
          f"largest 99th percentile: **{t_viol:.3f}**. These are the H3 thresholds (plan S10.9).", ""]
    L += ["## J. Stratified fixed-count calibration vs i.i.d. draw (true violation rate, infinite deployment)", "",
          f"{N_REPS_B} calibration draws per row; z = (violation - delta) in Monte Carlo s.e.", "",
          "| scenario | design | alpha | n_cal | mean cov | true violation | z vs delta |",
          "|---|---|---|---|---|---|---|"]
    for r in strat.itertuples():
        L.append(f"| {r.scenario} | {r.design} | {r.alpha:.2f} | {r.n_cal} | {r.mean_cov:.3f} | "
                 f"{r.true_viol:.4f} | {r.z_vs_delta:+.2f} |")
    L += ["", f"Largest z over stratified rows: {strat[strat['design'].str.startswith('strat')]['z_vs_delta'].max():+.2f}.",
          ""]
    L += ["## K. Approximate power of the per-cell excess-risk test (H5/H6; alpha = 0.20, one-sided)", "",
          "Normal approximation; effective n = answered volumes of the cell (coverage x groups). "
          "'Holm first' uses level 0.05/6, 'unadjusted' 0.05 (Holm's last step).", "",
          "| cell | groups | deployment volumes | coverage | answered volumes | true excess | power (Holm first) | "
          "power (unadjusted) |", "|---|---|---|---|---|---|---|---|"]
    for r in pw.itertuples():
        L.append(f"| {r.cell} | {r.groups} | {r.deploy_volumes} | {r.coverage:.2f} | {r.answered_volumes} | "
                 f"{r.excess:.2f} | {r.power_holm_first:.2f} | {r.power_unadjusted:.2f} |")
    L.append("")
    (out / "validity_summary.md").write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", type=Path, required=True, help="cell_counts.csv from cell_counts.py")
    ap.add_argument("--out", type=Path, required=True, help="output directory (holds power_design.csv)")
    args = ap.parse_args()
    cells = pd.read_csv(args.cells)
    mult = P.choose_start_mult(pd.read_csv(args.out / "power_design.csv"))
    groups = cell_groups(cells)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    h3 = run_h3_reference(groups, mult, rng)
    h3.to_csv(args.out / "validity_h3_reference.csv", index=False)
    print(f"A done in {time.time() - t0:.0f}s", flush=True)
    strat = run_stratified(groups, mult, rng)
    strat.to_csv(args.out / "validity_stratified.csv", index=False)
    print(f"B done in {time.time() - t0:.0f}s", flush=True)
    pw = run_cell_power(groups)
    pw.to_csv(args.out / "power_cells_h5h6.csv", index=False)
    write_report(h3, strat, pw, groups, mult, args.out)
    print((args.out / "validity_summary.md").read_text())


if __name__ == "__main__":
    main()
