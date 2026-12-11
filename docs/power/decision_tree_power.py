"""Planning numbers for the pre-registered decision tree (docs/analysis_plan.md S14).

Companion to ``power_ltt.py`` and ``validity_sim.py`` (same score model, same
fixed-sequence LTT, same start rule). Four experiments, all at the planning
population (clean_MedReasoner after rule V: 601 volume groups, n_cal = 299):

L. **Branch probabilities.** The primary endpoint is evaluated once, on one
   dataset, as the mean certified coverage C over R = 200 volume-level splits
   and the fraction f of splits that certify anything. The plan's branches
   (S14.1) are A: C >= 0.10 and f >= 0.50; B: C >= 0.02 and f >= 0.50 but not
   A; C (vacuous): otherwise. Each replicate here is a whole simulated dataset
   run through the 200-split procedure exactly as planned, so the table gives
   P(branch) under each planning scenario.
M. **Certified-coverage frontier** (S10.8a, the main result of branch C).
   Simultaneous one-sided Clopper-Pearson upper bounds U(tau, c) on the
   selective risk at the 10 fixed coverages of S10.7 and the 4 thresholds
   tau in {0.1, 0.3, 0.5, 0.7}, each at level delta / 40 (Bonferroni over the
   40 bounds), inverted to the certified coverage c*(tau, alpha) = the largest
   c with U(tau, c) <= alpha. Base rates per tau come from
   ``tau_to_base_error.md`` (mixture family, reported mean Dice).
N. **Guarantees with different semantics** (S10.10), which certify more
   because they promise less:
   * CRC on the joint loss 1{answered and Dice < tau}: largest grid coverage
     with (k_j + 1) / (n + 1) <= alpha_J; E[joint risk] <= alpha_J in
     expectation over the calibration draw. A useless signal already reaches
     coverage ~ alpha_J / p0, reported as the random-abstention baseline.
   * Conformal Alignment (conformal p-values + Benjamini-Hochberg) at FDR
     level 0.20 on a test batch of one item per deployment volume
     (m = 302): E[false discovery proportion] <= 0.20.
O. **Approximate power of H6c** (the U-MRG-6K super-category shift, S11.4),
   normal approximation as in ``validity_sim.py`` Table K, single one-sided
   test at level 0.05.

Usage::

    .venv/bin/python -I docs/power/decision_tree_power.py \
        --cells docs/power/outputs/cell_counts.csv --out docs/power/outputs
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))  # siblings (-I drops the script dir)
import power_ltt as P  # noqa: E402
import validity_sim as V  # noqa: E402

SEED: int = 20261104 + 13
N_DATASETS: int = 200          # experiment L: simulated datasets per scenario
N_SPLITS: int = V.N_SPLITS     # R = 200, as in the plan
N_REPS: int = 2000             # experiments M and N: calibration draws per scenario
ALPHA: float = 0.20
DELTA: float = 0.10
#: Branch rule (plan S14.1): (minimum mean coverage, minimum fraction of certifying splits).
BRANCH_A: tuple[float, float] = (0.10, 0.50)
BRANCH_B: tuple[float, float] = (0.02, 0.50)
#: Frontier thresholds and their planning base error rates (tau_to_base_error.md, mixture family).
FRONTIER_P0: dict[float, float] = {0.1: 0.47, 0.3: 0.50, 0.5: 0.55, 0.7: 0.70}
FRONTIER_ALPHAS: list[float] = [0.10, 0.20, 0.30, 0.40]
CRC_ALPHAS: list[float] = [0.05, 0.10]
CA_LEVEL: float = 0.20
#: H6c populations (rule V, 44/35 shared groups dropped): target-half volume groups.
H6C_TARGETS: dict[str, int] = {"clean_MedReasoner pooled": 223, "clean_MedReasoner MRI only": 61,
                               "full pooled (leaky, descriptive)": 337}


# ----------------------------------------------------------------------------- L. branches
def branch_dataset(sc: P.Scenario, groups: np.ndarray, mult: float, rng: np.random.Generator
                   ) -> tuple[float, float]:
    """(mean realised coverage, fraction of certifying splits) of the 200-split procedure on one dataset."""
    cell_of = np.repeat(np.arange(len(groups)), groups)
    s, err = V.draw_units(sc, cell_of.size, rng)
    cal = V.stratified_cal_mask(cell_of, groups, N_SPLITS, rng)
    n_cal = int(cal[0].sum())
    n_dep = cell_of.size - n_cal
    order = np.argsort(cal, axis=1, kind="stable")
    s_split, e_split = s[order], err[order]
    s_dep = s_split[:, :n_dep]
    s_cal, e_cal = s_split[:, n_dep:], e_split[:, n_dep:]
    dep_desc = -np.sort(-s_dep, axis=1)
    k = np.ceil(np.round(P.COVERAGE_GRID * n_dep, 9)).astype(int)
    lam = dep_desc[:, k - 1]
    lam[:, -1] = -np.inf
    ans = s_cal[:, None, :] >= lam[:, :, None]
    n_ans = ans.sum(axis=2)
    k_err = (ans & e_cal[:, None, :]).sum(axis=2)
    sel = P.fixed_sequence(n_ans, k_err, P.kmax_table(ALPHA, DELTA), P.start_index(n_cal, ALPHA, DELTA, mult))
    lam_sel = np.where(sel >= 0, lam[np.arange(N_SPLITS), np.maximum(sel, 0)], np.inf)
    cov = (s_dep >= lam_sel[:, None]).mean(axis=1)
    return float(cov.mean()), float((sel >= 0).mean())


def classify(mean_cov: float, frac_cert: float) -> str:
    """Branch label of the plan's decision tree."""
    if mean_cov >= BRANCH_A[0] and frac_cert >= BRANCH_A[1]:
        return "A"
    if mean_cov >= BRANCH_B[0] and frac_cert >= BRANCH_B[1]:
        return "B"
    return "C"


def run_branches(groups: np.ndarray, mult: float, rng: np.random.Generator) -> pd.DataFrame:
    """P(branch) per planning scenario."""
    configs = [(0.55, a, "binormal") for a in [0.70, 0.75, 0.80, 0.85, 0.90]]
    configs += [(0.55, 0.80, "confident_errors"), (0.55, 0.90, "confident_errors"),
                (0.55, 0.75, "light_tailed_errors"), (0.55, 0.80, "light_tailed_errors"),
                (0.65, 0.80, "binormal"), (0.65, 0.90, "binormal")]
    rows: list[dict[str, object]] = []
    for p0, auc, shape in configs:
        sc = P.Scenario(p0, auc, shape)
        res = np.array([branch_dataset(sc, groups, mult, rng) for _ in range(N_DATASETS)])
        lab = np.array([classify(c, f) for c, f in res])
        rows.append({"p0": p0, "auroc": auc, "shape": shape, "alpha": ALPHA, "delta": DELTA,
                     "n_units": int(groups.sum()), "n_cal": int((groups // 2).sum()),
                     "mean_C": float(res[:, 0].mean()), "q10_C": float(np.quantile(res[:, 0], 0.10)),
                     "q90_C": float(np.quantile(res[:, 0], 0.90)), "mean_f": float(res[:, 1].mean()),
                     "P_A": float((lab == "A").mean()), "P_B": float((lab == "B").mean()),
                     "P_C": float((lab == "C").mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- M. frontier
def ucb_index(c: float) -> int:
    """0-based COVERAGE_GRID index of a fixed coverage level."""
    return int(round(c * 100)) - 1


def run_frontier(n_cal: int, rng: np.random.Generator) -> pd.DataFrame:
    """Median simultaneous bound U(tau, c) and the implied certified coverage per alpha."""
    level = 1.0 - DELTA / (len(FRONTIER_P0) * len(P.UCB_COVERAGES))
    idx = np.array([ucb_index(c) for c in P.UCB_COVERAGES])
    rows: list[dict[str, object]] = []
    for auc in [0.70, 0.80, 0.90]:
        for tau, p0 in FRONTIER_P0.items():
            sc = P.Scenario(p0, auc, "binormal")
            thr, risk = P.population_curve(sc)
            n_ans, k_err = P.simulate_counts(sc, n_cal, N_REPS, thr, rng)
            u = P.clopper_pearson_upper(k_err[:, idx], n_ans[:, idx], level)        # (reps, 10)
            for j, c in enumerate(P.UCB_COVERAGES):
                rows.append({"auroc": auc, "tau": tau, "p0": p0, "kind": "bound", "coverage": float(c),
                             "alpha": np.nan, "value": float(np.median(u[:, j])),
                             "true_risk": float(risk[idx[j]])})
            for a in FRONTIER_ALPHAS:
                ok = u <= a
                cert = np.where(ok.any(axis=1),
                                P.UCB_COVERAGES[np.where(ok, np.arange(len(idx)), -1).max(axis=1)], 0.0)
                rows.append({"auroc": auc, "tau": tau, "p0": p0, "kind": "certified_coverage", "coverage": np.nan,
                             "alpha": a, "value": float(cert.mean()), "true_risk": np.nan,
                             "p_pos": float((cert > 0).mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- N. other semantics
def conformal_alignment_fraction(sc: P.Scenario, n: int, m: int, level: float, reps: int,
                                 rng: np.random.Generator) -> tuple[float, float]:
    """(mean fraction of the test batch selected, mean FDP) for conformal p-values + BH."""
    frac = np.empty(reps)
    fdp = np.empty(reps)
    crit = level * np.arange(1, m + 1) / m
    for r in range(reps):
        s_c, e_c = V.draw_units(sc, n, rng)
        s_t, e_t = V.draw_units(sc, m, rng)
        null = np.sort(s_c[e_c])
        n_ge = null.size - np.searchsorted(null, s_t, side="left")
        pv = (1.0 + n_ge) / (n + 1.0)
        below = np.flatnonzero(np.sort(pv) <= crit)
        if below.size == 0:
            frac[r], fdp[r] = 0.0, 0.0
            continue
        sel = pv <= crit[below[-1]]
        frac[r] = sel.mean()
        fdp[r] = (sel & e_t).sum() / max(1, sel.sum())
    return float(frac.mean()), float(fdp.mean())


def run_semantics(n_cal: int, n_test: int, mult: float, rng: np.random.Generator) -> pd.DataFrame:
    """Certified coverage of LTT (primary), CRC joint risk and Conformal Alignment FDR."""
    rows: list[dict[str, object]] = []
    for shape in ["binormal", "confident_errors"]:
        for auc in [0.70, 0.80, 0.90]:
            sc = P.Scenario(0.55, auc, shape)
            thr, risk = P.population_curve(sc)
            n_ans, k_err = P.simulate_counts(sc, n_cal, N_REPS, thr, rng)
            sel = P.fixed_sequence(n_ans, k_err, P.kmax_table(ALPHA, DELTA),
                                   P.start_index(n_cal, ALPHA, DELTA, mult))
            cov = np.where(sel >= 0, P.COVERAGE_GRID[np.maximum(sel, 0)], 0.0)
            hit = sel >= 0
            rows.append({"shape": shape, "auroc": auc, "method": "LTT selective risk (primary)",
                         "level": ALPHA, "mean_coverage": float(cov.mean()), "p_pos": float(hit.mean()),
                         "mean_selective_risk": float(risk[sel[hit]].mean()) if hit.any() else np.nan,
                         "random_signal_coverage": 0.0})
            for a in CRC_ALPHAS:
                ok = (k_err + 1.0) / (n_cal + 1.0) <= a                        # prefix in coverage
                last = np.where(ok, np.arange(P.J), -1).max(axis=1)
                cov_c = np.where(last >= 0, P.COVERAGE_GRID[np.maximum(last, 0)], 0.0)
                rsk = np.where(last >= 0, risk[np.maximum(last, 0)], np.nan)
                rows.append({"shape": shape, "auroc": auc, "method": "CRC joint risk", "level": a,
                             "mean_coverage": float(cov_c.mean()), "p_pos": float((cov_c > 0).mean()),
                             "mean_selective_risk": float(np.nanmean(rsk)) if np.isfinite(rsk).any() else np.nan,
                             "random_signal_coverage": a / sc.p0})
            frac, fdp = conformal_alignment_fraction(sc, n_cal, n_test, CA_LEVEL, N_REPS // 4, rng)
            rows.append({"shape": shape, "auroc": auc, "method": "Conformal Alignment FDR", "level": CA_LEVEL,
                         "mean_coverage": frac, "p_pos": np.nan, "mean_selective_risk": fdp,
                         "random_signal_coverage": 0.0})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- O. H6c power
def run_h6c_power() -> pd.DataFrame:
    """Normal-approximation power of the single one-sided H6c excess-risk test (level 0.05)."""
    rows: list[dict[str, object]] = []
    for name, g in H6C_TARGETS.items():
        for cov in [0.20, 0.40]:
            n_eff = cov * g
            for ex in [0.10, 0.20]:
                r = ALPHA + ex
                se = math.sqrt(r * (1 - r) / n_eff)
                rows.append({"population": name, "target_groups": g, "coverage": cov,
                             "answered_volumes": round(n_eff, 1), "excess": ex,
                             "power": float(stats.norm.cdf(ex / se - stats.norm.ppf(0.95)))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report
def write_report(br: pd.DataFrame, fr: pd.DataFrame, sem: pd.DataFrame, h6c: pd.DataFrame,
                 mult: float, out: Path) -> None:
    L: list[str] = ["# Decision-tree planning numbers (branches, frontier, other guarantees, H6c power)", "",
                    f"Seed {SEED}; start multiplier {mult:g}; alpha = {ALPHA}, delta = {DELTA}, tau = 0.5 unless "
                    "stated; population = clean_MedReasoner after rule V (601 volume groups, n_cal = 299).", ""]
    L += ["## L. Probability of each branch of the decision tree (plan S14.1)", "",
          f"{N_DATASETS} simulated datasets per row, each run through R = {N_SPLITS} splits. "
          f"C = mean certified coverage over splits; f = fraction of splits that certify anything. "
          f"A: C >= {BRANCH_A[0]} and f >= {BRANCH_A[1]}; B: C >= {BRANCH_B[0]} and f >= {BRANCH_B[1]}, not A; "
          "C: otherwise.", "",
          "| p0 | AUROC | shape | mean C | C q10-q90 | mean f | P(A) | P(B) | P(C, vacuous) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in br.itertuples():
        L.append(f"| {r.p0:.2f} | {r.auroc:.2f} | {r.shape} | {r.mean_C:.3f} | {r.q10_C:.3f}-{r.q90_C:.3f} | "
                 f"{r.mean_f:.2f} | {r.P_A:.2f} | {r.P_B:.2f} | {r.P_C:.2f} |")
    L += ["", "## M. Certified-coverage frontier (plan S10.8a): simultaneous bounds at level "
          f"1 - delta/{len(FRONTIER_P0) * len(P.UCB_COVERAGES)}", "",
          f"n_cal = 299, binormal, {N_REPS} calibration draws. Median U(tau, c) (true selective risk in brackets).", "",
          "| AUROC | tau (p0) | " + " | ".join(f"c={c:.2f}" for c in P.UCB_COVERAGES) + " |",
          "|---|---|" + "---|" * len(P.UCB_COVERAGES)]
    b = fr[fr["kind"] == "bound"]
    for (auc, tau), g in b.groupby(["auroc", "tau"]):
        cells = " | ".join(f"{v:.2f} ({t:.2f})" for v, t in zip(g["value"], g["true_risk"]))
        L.append(f"| {auc:.2f} | {tau:.1f} ({FRONTIER_P0[tau]:.2f}) | {cells} |")
    L += ["", "Certified coverage c*(tau, alpha) read off the simultaneous frontier (mean over draws; "
          "P[c* > 0] in brackets):", "",
          "| AUROC | tau | " + " | ".join(f"alpha={a:.2f}" for a in FRONTIER_ALPHAS) + " |",
          "|---|---|" + "---|" * len(FRONTIER_ALPHAS)]
    cc = fr[fr["kind"] == "certified_coverage"]
    for (auc, tau), g in cc.groupby(["auroc", "tau"]):
        cells = " | ".join(f"{v:.2f} ({p:.2f})" for v, p in zip(g["value"], g["p_pos"]))
        L.append(f"| {auc:.2f} | {tau:.1f} | {cells} |")
    L += ["", "## N. Guarantees with different semantics (plan S10.10), p0 = 0.55, n_cal = 299", "",
          "Coverage = fraction of the deployment population answered (Conformal Alignment: fraction of a "
          "302-item test batch selected). 'Risk' = mean population selective risk at the selected rule "
          "(Conformal Alignment: mean FDP). Random-signal coverage = what a useless score reaches.", "",
          "| shape | AUROC | method | level | mean coverage | P(cov > 0) | risk among answered | random-signal coverage |",
          "|---|---|---|---|---|---|---|---|"]
    for r in sem.itertuples():
        pp = "" if not np.isfinite(r.p_pos) else f"{r.p_pos:.2f}"
        rk = "" if not np.isfinite(r.mean_selective_risk) else f"{r.mean_selective_risk:.2f}"
        L.append(f"| {r.shape} | {r.auroc:.2f} | {r.method} | {r.level:.2f} | {r.mean_coverage:.2f} | {pp} | "
                 f"{rk} | {r.random_signal_coverage:.2f} |")
    L += ["", "## O. Approximate power of H6c (U-MRG-6K super-category shift; one-sided, level 0.05)", "",
          "Normal approximation; effective n = coverage x target-half volume groups (as Table K of "
          "validity_summary.md).", "",
          "| population | target groups | coverage | answered volumes | true excess | power |",
          "|---|---|---|---|---|---|"]
    for r in h6c.itertuples():
        L.append(f"| {r.population} | {r.target_groups} | {r.coverage:.2f} | {r.answered_volumes} | "
                 f"{r.excess:.2f} | {r.power:.2f} |")
    L.append("")
    (out / "decision_tree_summary.md").write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", type=Path, required=True, help="cell_counts.csv from cell_counts.py")
    ap.add_argument("--out", type=Path, required=True, help="output directory (holds power_design.csv)")
    args = ap.parse_args()
    cells = pd.read_csv(args.cells)
    mult = P.choose_start_mult(pd.read_csv(args.out / "power_design.csv"))
    groups = V.cell_groups(cells)
    n_cal = int((groups // 2).sum())
    n_test = int(groups.sum()) - n_cal
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    br = run_branches(groups, mult, rng)
    print(f"L done in {time.time() - t0:.0f}s", flush=True)
    fr = run_frontier(n_cal, rng)
    print(f"M done in {time.time() - t0:.0f}s", flush=True)
    sem = run_semantics(n_cal, n_test, mult, rng)
    print(f"N done in {time.time() - t0:.0f}s", flush=True)
    h6c = run_h6c_power()
    br.to_csv(args.out / "decision_tree_branches.csv", index=False)
    fr.to_csv(args.out / "decision_tree_frontier.csv", index=False)
    sem.to_csv(args.out / "decision_tree_semantics.csv", index=False)
    h6c.to_csv(args.out / "power_h6c.csv", index=False)
    write_report(br, fr, sem, h6c, mult, args.out)
    print((args.out / "decision_tree_summary.md").read_text())


if __name__ == "__main__":
    main()
