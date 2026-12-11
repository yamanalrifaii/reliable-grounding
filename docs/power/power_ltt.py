"""Power analysis for the selective-risk guarantee P(Dice < tau | answered) <= alpha.

Simulates the pre-registered certification procedure (docs/analysis_plan.md, S10.3):

* Loss per item: err = 1{Dice < tau}; abstention score s (higher = more confident).
* Calibration: n_cal exchangeable units (one item per calibration volume).
* Threshold grid: lambda_j = the score quantile that answers a fraction
  c_j = j/100 (j = 1..100) of the *deployment* population. In the real
  analysis it is computed from the label-free scores of the deployment half, so
  it is independent of the calibration data; here it is the exact population
  quantile (an infinitely large deployment half).
* Null H_j: R(lambda_j) = P(err | s >= lambda_j) > alpha. Exact binomial
  p-value conditional on the answered count: p_j = BinomCDF(k_j; n_j, alpha),
  with n_j answered and k_j errors among the calibration items (p_j = 1 if n_j = 0).
* Fixed-sequence testing (FWER <= delta) from c_{j0} upward; stop at the first
  non-rejection; certify the largest rejected coverage. The start index j0 is
  the first grid point with c_j * n_cal >= mult * m0(alpha, delta), where
  m0 = ceil(log delta / log(1 - alpha)) is the zero-error minimum.
* Comparator: Bonferroni over a 10-point coverage grid (each test at delta/10).

Score model (per scenario): base error rate p0 = P(err); correct items'
scores are N(d, 1). Three ROC shapes bracket how "pure" the top of the score
distribution is at a given AUROC:

* ``binormal`` (neutral): errors N(0, 1);
* ``confident_errors`` (pessimistic): a fraction u = 0.15 of errors are drawn
  from the correct-item law (confidently wrong, e.g. all K chains agreeing on
  the wrong organ), the rest N(0, 1);
* ``light_tailed_errors`` (optimistic): errors N(0, 0.6^2), so few errors reach
  the top of the score range.

A separate sweep (Table H) varies the confidently-wrong fraction u over
{0, 0.05, 0.10, 0.15, 0.20} at the planning n (shapes ``confident_errors_uNN``).

d is chosen so that the score's AUROC for separating correct from erroneous
items equals the target AUROC.

Outputs (in --out):
  power_design.csv      start-rule and Bonferroni comparison (planning scenarios)
  power_grid.csv        full grid with the chosen start rule
  power_ucb.csv         expected certified risk at fixed coverage (planning n)
  power_usweep.csv      sweep over the confidently-wrong fraction u (planning n)
  power_summary.md      tables quoted in docs/analysis_plan.md
  primary_selection.md  the pre-registered selection of (alpha, delta)

Usage::

    .venv/bin/python -I docs/power/power_ltt.py \
        --cells docs/power/outputs/cell_counts.csv --out docs/power/outputs
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------- constants
SEED: int = 20261104
N_REPS: int = 1000
COVERAGE_GRID: np.ndarray = np.arange(1, 101) / 100.0  # c_j, j = 1..100
J: int = len(COVERAGE_GRID)
BONF_GRID: np.ndarray = np.array([0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00])
ALPHAS: list[float] = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
DELTAS: list[float] = [0.05, 0.10]
P0S: list[float] = [0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80]
AUROCS: list[float] = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
#: shape -> (u = fraction of confident errors, sigma of the error-score law)
SHAPES: dict[str, tuple[float, float]] = {
    "binormal": (0.0, 1.0),
    "confident_errors": (0.15, 1.0),
    "light_tailed_errors": (0.0, 0.6),
    # Only used by the u-sweep (Table H).
    "confident_errors_u05": (0.05, 1.0),
    "confident_errors_u10": (0.10, 1.0),
    "confident_errors_u20": (0.20, 1.0),
}
#: Shapes of the main design, grid and UCB experiments.
GRID_SHAPES: tuple[str, ...] = ("binormal", "confident_errors", "light_tailed_errors")
#: (label u, shape) pairs of the u-sweep.
USWEEP: list[tuple[float, str]] = [(0.0, "binormal"), (0.05, "confident_errors_u05"),
                                   (0.10, "confident_errors_u10"), (0.15, "confident_errors"),
                                   (0.20, "confident_errors_u20")]
UCB_COVERAGES: np.ndarray = np.array([0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00])
START_MULTS: list[float] = [1.0, 1.5, 2.0, 3.0]
SUBSETS_FOR_GRID: list[str] = [
    "full", "MedReasoner_trainvol_removed", "clean_MedReasoner", "clean_MedPLIB", "clean_shared_strict",
]

# Pre-registered planning scenario and selection rule (analysis_plan.md S10.5).
PLAN_P0: float = 0.55          # tau = 0.5, mixture family, reported mean Dice 0.378
PESS_P0: float = 0.65          # clean items, mean Dice ~0.30-0.34
PLAN_AUROC: float = 0.80       # best signal (K-chain mask agreement), prior evidence
PESS_AUROC: float = 0.70
PLAN_SUBSET: str = "clean_MedReasoner"
CLINICAL_ALPHAS: list[float] = [0.05, 0.10, 0.15, 0.20]   # alpha > 0.20 not clinically meaningful
PRIMARY_DELTA: float = 0.10
MIN_EXPECTED_COVERAGE: float = 0.15
MIN_P_NONVACUOUS: float = 0.90


# ----------------------------------------------------------------------------- model
@dataclass(frozen=True)
class Scenario:
    """Joint law of (err, score)."""

    p0: float
    auroc: float
    shape: str

    @property
    def u(self) -> float:
        """Fraction of errors that look like correct items."""
        return SHAPES[self.shape][0]

    @property
    def sigma_err(self) -> float:
        """Standard deviation of the (non-confident) error-score law."""
        return SHAPES[self.shape][1]

    @property
    def d(self) -> float:
        """Mean separation giving the target AUROC.

        AUROC = (1 - u) * Phi(d / sqrt(1 + sigma_err^2)) + u / 2.
        """
        target = (self.auroc - 0.5 * self.u) / (1.0 - self.u)
        if not 0.5 <= target < 1.0:
            raise ValueError(f"AUROC {self.auroc} unreachable with u={self.u}")
        return math.sqrt(1.0 + self.sigma_err**2) * float(stats.norm.ppf(target))


def population_curve(sc: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """Thresholds t_j answering coverage c_j, and the selective risk r_j at each."""
    t = np.linspace(-10.0, sc.d + 10.0, 40001)
    sf_err = (1 - sc.u) * stats.norm.sf(t / sc.sigma_err) + sc.u * stats.norm.sf(t - sc.d)
    sf_ok = stats.norm.sf(t - sc.d)
    cov = sc.p0 * sf_err + (1 - sc.p0) * sf_ok          # decreasing in t
    err_mass = sc.p0 * sf_err
    thr = np.interp(COVERAGE_GRID, cov[::-1], t[::-1])
    thr[-1] = -np.inf                                   # c = 1 answers everything
    risk = np.interp(COVERAGE_GRID, cov[::-1], err_mass[::-1]) / COVERAGE_GRID
    risk[-1] = sc.p0
    return thr, risk


def oracle_coverage(risk: np.ndarray, alpha: float) -> float:
    """Largest grid coverage whose population selective risk is <= alpha (0 if none)."""
    ok = np.nonzero(risk <= alpha)[0]
    return float(COVERAGE_GRID[ok.max()]) if ok.size else 0.0


def simulate_counts(
    sc: Scenario, n: int, reps: int, thr: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Answered counts n_j and error counts k_j, shape (reps, J), for calibration sets of size n."""
    err = rng.random((reps, n)) < sc.p0
    confident = rng.random((reps, n)) < sc.u
    is_err_law = err & ~confident
    z = rng.standard_normal((reps, n))
    s = np.where(is_err_law, sc.sigma_err * z, sc.d + z)
    asc = thr[::-1]                                     # ascending thresholds
    n_le = np.searchsorted(asc, s, side="right")        # thresholds <= s
    first = J - n_le                                    # first answered index (J = never)
    offs = (np.arange(reps)[:, None] * (J + 1) + first).ravel()
    tot = np.bincount(offs, minlength=reps * (J + 1)).reshape(reps, J + 1)[:, :J]
    errs = np.bincount(offs, weights=err.ravel(), minlength=reps * (J + 1)).reshape(reps, J + 1)[:, :J]
    return np.cumsum(tot, axis=1), np.cumsum(errs, axis=1).astype(np.int64)


_KMAX_CACHE: dict[tuple[float, float], np.ndarray] = {}


def kmax_table(alpha: float, delta: float, n_max: int = 2600) -> np.ndarray:
    """kmax[n] = largest k with BinomCDF(k; n, alpha) <= delta (-1 if none, incl. n = 0)."""
    key = (alpha, delta)
    if key not in _KMAX_CACHE:
        out = np.full(n_max + 1, -1, dtype=np.int64)
        for n in range(1, n_max + 1):
            ks = np.arange(0, n + 1)
            ok = np.nonzero(stats.binom.cdf(ks, n, alpha) <= delta)[0]
            out[n] = ok.max() if ok.size else -1
        _KMAX_CACHE[key] = out
    return _KMAX_CACHE[key]


def m0(alpha: float, delta: float) -> int:
    """Zero-error minimum answered count."""
    return math.ceil(math.log(delta) / math.log(1.0 - alpha))


def start_index(n: int, alpha: float, delta: float, mult: float) -> int:
    """0-based index of the first tested grid point (J if the cell is uncertifiable)."""
    need = mult * m0(alpha, delta)
    if need > n:
        return J
    return max(0, math.ceil(round(need / n * 100, 9)) - 1)


def fixed_sequence(n_ans: np.ndarray, k_err: np.ndarray, kmax: np.ndarray, j0: int) -> np.ndarray:
    """Selected 0-based grid index per replicate (-1 = nothing certified)."""
    reps = n_ans.shape[0]
    if j0 >= J:
        return np.full(reps, -1)
    rej = k_err[:, j0:] <= kmax[n_ans[:, j0:]]
    fail = ~rej
    has_fail = fail.any(axis=1)
    first_fail = fail.argmax(axis=1)
    sel = np.where(has_fail, j0 + first_fail - 1, J - 1)
    return np.where(sel < j0, -1, sel)


def bonferroni(n_ans: np.ndarray, k_err: np.ndarray, kmax_b: np.ndarray) -> np.ndarray:
    """Largest Bonferroni-rejected coverage on BONF_GRID (index into COVERAGE_GRID; -1 = none)."""
    idx = np.rint(BONF_GRID * 100).astype(int) - 1
    rej = k_err[:, idx] <= kmax_b[n_ans[:, idx]]
    any_rej = rej.any(axis=1)
    last = rej.shape[1] - 1 - np.argmax(rej[:, ::-1], axis=1)
    return np.where(any_rej, idx[last], -1)


def summarise(
    sel: np.ndarray, risk: np.ndarray, alpha: float, n_test: int, rng: np.random.Generator
) -> dict[str, float]:
    """Coverage and validity summaries for selected indices."""
    cov = np.where(sel >= 0, COVERAGE_GRID[np.maximum(sel, 0)], 0.0)
    r = np.where(sel >= 0, risk[np.maximum(sel, 0)], 0.0)
    # Measured violation on a finite deployment half of n_test units (one item per volume).
    a = rng.binomial(n_test, cov)
    k = rng.binomial(a, r)
    meas = (a > 0) & (k > alpha * a)
    return {
        "mean_cov": float(cov.mean()),
        "sd_cov": float(cov.std(ddof=1)),
        "q10_cov": float(np.quantile(cov, 0.10)),
        "median_cov": float(np.median(cov)),
        "p_cov_pos": float((cov > 0).mean()),
        "p_cov_ge10": float((cov >= 0.10).mean()),
        "true_viol": float((r > alpha).mean()),
        "meas_viol": float(meas.mean()),
    }


# ----------------------------------------------------------------------------- experiments
def n_values(cells: pd.DataFrame) -> dict[tuple[str, str], int]:
    """(subset, cell) -> n_cal for the subsets used in the grid."""
    part = cells[cells["subset"].isin(SUBSETS_FOR_GRID)]
    return {(r.subset, r.cell): int(r.n_cal_one_per_volume) for r in part.itertuples()}


def run_design(cells: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Compare start multipliers and Bonferroni on the planning scenarios."""
    nv = n_values(cells)
    ns = sorted({nv[(s, "POOLED")] for s in ["full", "clean_MedReasoner", "clean_shared_strict"]}
                | {nv[("clean_MedReasoner", c)] for c in ["CT", "MRI", "ENDO+DERM+FUNDUS+OCT"]})
    rows: list[dict[str, object]] = []
    for p0 in [0.45, 0.55, 0.65]:
        for auc in [0.70, 0.80, 0.90]:
            for shape in GRID_SHAPES:
                sc = Scenario(p0, auc, shape)
                thr, risk = population_curve(sc)
                for n in ns:
                    n_ans, k_err = simulate_counts(sc, n, N_REPS, thr, rng)
                    for alpha in [0.10, 0.15, 0.20]:
                        for delta in DELTAS:
                            km = kmax_table(alpha, delta)
                            base = {"p0": p0, "auroc": auc, "shape": shape, "n_cal": n,
                                    "alpha": alpha, "delta": delta,
                                    "oracle_cov": oracle_coverage(risk, alpha)}
                            for mult in START_MULTS:
                                sel = fixed_sequence(n_ans, k_err, km, start_index(n, alpha, delta, mult))
                                rows.append(base | {"method": f"fst_x{mult:g}"}
                                            | summarise(sel, risk, alpha, n, rng))
                            sel = bonferroni(n_ans, k_err, kmax_table(alpha, delta / len(BONF_GRID)))
                            rows.append(base | {"method": "bonferroni10"} | summarise(sel, risk, alpha, n, rng))
    return pd.DataFrame(rows)


def choose_start_mult(design: pd.DataFrame) -> float:
    """Start multiplier with the highest mean certified coverage averaged over the design grid."""
    fst = design[design["method"].str.startswith("fst_")]
    best = fst.groupby("method")["mean_cov"].mean().idxmax()
    return float(best.removeprefix("fst_x"))


def run_grid(cells: pd.DataFrame, mult: float, rng: np.random.Generator) -> pd.DataFrame:
    """Full grid with the chosen start rule."""
    nv = n_values(cells)
    ns = sorted(set(nv.values()))
    rows: list[dict[str, object]] = []
    for p0 in P0S:
        for auc in AUROCS:
            for shape in GRID_SHAPES:
                sc = Scenario(p0, auc, shape)
                thr, risk = population_curve(sc)
                for n in ns:
                    n_ans, k_err = simulate_counts(sc, n, N_REPS, thr, rng)
                    for alpha in ALPHAS:
                        for delta in DELTAS:
                            sel = fixed_sequence(n_ans, k_err, kmax_table(alpha, delta),
                                                 start_index(n, alpha, delta, mult))
                            rows.append({"p0": p0, "auroc": auc, "shape": shape, "n_cal": n,
                                         "alpha": alpha, "delta": delta,
                                         "oracle_cov": oracle_coverage(risk, alpha)}
                                        | summarise(sel, risk, alpha, n, rng))
    return pd.DataFrame(rows)


def run_usweep(cells: pd.DataFrame, mult: float, rng: np.random.Generator) -> pd.DataFrame:
    """Certified coverage as the confidently-wrong fraction u grows (planning n, p0 = 0.55, delta = 0.10)."""
    n_plan = n_values(cells)[(PLAN_SUBSET, "POOLED")]
    rows: list[dict[str, object]] = []
    for u, shape in USWEEP:
        for auc in [0.80, 0.85, 0.90]:
            sc = Scenario(PLAN_P0, auc, shape)
            try:
                _ = sc.d
            except ValueError:  # AUROC > 1 - u/2 is unreachable when a fraction u of errors mimics correct items
                continue
            thr, risk = population_curve(sc)
            n_ans, k_err = simulate_counts(sc, n_plan, N_REPS, thr, rng)
            for alpha in [0.20, 0.25, 0.30]:
                sel = fixed_sequence(n_ans, k_err, kmax_table(alpha, PRIMARY_DELTA),
                                     start_index(n_plan, alpha, PRIMARY_DELTA, mult))
                rows.append({"u": u, "shape": shape, "p0": PLAN_P0, "auroc": auc, "n_cal": n_plan,
                             "alpha": alpha, "delta": PRIMARY_DELTA, "oracle_cov": oracle_coverage(risk, alpha)}
                            | summarise(sel, risk, alpha, n_plan, rng))
    return pd.DataFrame(rows)


def clopper_pearson_upper(k: np.ndarray, n: np.ndarray, level: float) -> np.ndarray:
    """One-sided Clopper-Pearson upper bound at confidence `level` (1.0 when n = 0 or k = n)."""
    out = np.ones(k.shape, dtype=float)
    ok = (n > 0) & (k < n)
    out[ok] = stats.beta.ppf(level, k[ok] + 1, n[ok] - k[ok])
    return out


def run_ucb(cells: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Certified selective risk at fixed coverage levels (key secondary endpoint).

    Simultaneous over the UCB_COVERAGES levels by Bonferroni (each bound at
    confidence 1 - delta / len(UCB_COVERAGES)).
    """
    n_plan = n_values(cells)[(PLAN_SUBSET, "POOLED")]
    idx = np.rint(UCB_COVERAGES * 100).astype(int) - 1
    rows: list[dict[str, object]] = []
    for p0 in [0.50, 0.55, 0.65]:
        for auc in AUROCS:
            for shape in GRID_SHAPES:
                sc = Scenario(p0, auc, shape)
                thr, risk = population_curve(sc)
                n_ans, k_err = simulate_counts(sc, n_plan, N_REPS, thr, rng)
                for delta in DELTAS:
                    ucb = clopper_pearson_upper(k_err[:, idx], n_ans[:, idx], 1 - delta / len(idx))
                    for j, c in enumerate(UCB_COVERAGES):
                        rows.append({"p0": p0, "auroc": auc, "shape": shape, "n_cal": n_plan, "delta": delta,
                                     "coverage": float(c), "true_risk": float(risk[idx[j]]),
                                     "median_ucb": float(np.median(ucb[:, j])),
                                     "q90_ucb": float(np.quantile(ucb[:, j], 0.9)),
                                     "p_ucb_below_true": float((ucb[:, j] < risk[idx[j]]).mean())})
    return pd.DataFrame(rows)


def exact_cp_miscoverage(n: int, p: float, level: float) -> float:
    """Exact P(Clopper-Pearson upper bound at `level` < p) for k ~ Binomial(n, p)."""
    ks = np.arange(n + 1)
    ucb = clopper_pearson_upper(ks, np.full(n + 1, n), level)
    return float(stats.binom.pmf(ks, n, p)[ucb < p].sum())


# ----------------------------------------------------------------------------- reporting
def _lookup(grid: pd.DataFrame, **kw: object) -> pd.Series:
    q = grid
    for k, v in kw.items():
        q = q[np.isclose(q[k], v)] if isinstance(v, float) else q[q[k] == v]
    if len(q) != 1:
        raise KeyError(f"{kw} matched {len(q)} rows")
    return q.iloc[0]


def fmt_cov(row: pd.Series) -> str:
    """'mean (P>0)' cell."""
    return f"{row['mean_cov']:.2f} ({row['p_cov_pos']:.2f})"


def select_primary(grid: pd.DataFrame, n_plan: int) -> tuple[float, list[str]]:
    """Apply the pre-registered selection rule; return alpha and an audit trail."""
    trail = [
        f"Planning scenario: p0={PLAN_P0}, AUROC={PLAN_AUROC}, binormal, n_cal={n_plan} "
        f"({PLAN_SUBSET} pooled), delta={PRIMARY_DELTA}.",
        f"Rule: smallest alpha in {CLINICAL_ALPHAS} with E[certified coverage] >= {MIN_EXPECTED_COVERAGE} "
        f"and P(certified coverage > 0) >= {MIN_P_NONVACUOUS}; if none qualifies, alpha = {CLINICAL_ALPHAS[-1]} "
        "and the primary endpoint is flagged at risk of vacuity.",
        "",
        "| alpha | E[cov] | P(cov>0) | P(cov>=0.10) | oracle cov | qualifies |",
        "|---|---|---|---|---|---|",
    ]
    chosen: float | None = None
    for a in CLINICAL_ALPHAS:
        r = _lookup(grid, p0=PLAN_P0, auroc=PLAN_AUROC, shape="binormal", n_cal=n_plan,
                    alpha=a, delta=PRIMARY_DELTA)
        ok = r["mean_cov"] >= MIN_EXPECTED_COVERAGE and r["p_cov_pos"] >= MIN_P_NONVACUOUS
        trail.append(f"| {a:.2f} | {r['mean_cov']:.3f} | {r['p_cov_pos']:.3f} | {r['p_cov_ge10']:.3f} | "
                     f"{r['oracle_cov']:.2f} | {'yes' if ok else 'no'} |")
        if ok and chosen is None:
            chosen = a
    if chosen is None:
        chosen = CLINICAL_ALPHAS[-1]
        trail.append("\nNo alpha qualified: primary alpha set to the clinical maximum; vacuity risk flagged.")
    trail.append(f"\n**Selected primary alpha = {chosen:.2f}, delta = {PRIMARY_DELTA:.2f}, tau = 0.5.**")
    return chosen, trail


def write_reports(cells: pd.DataFrame, design: pd.DataFrame, grid: pd.DataFrame,
                  ucb: pd.DataFrame, usweep: pd.DataFrame, mult: float, out: Path) -> None:
    """Markdown tables for the analysis plan."""
    nv = n_values(cells)
    n_plan = nv[(PLAN_SUBSET, "POOLED")]
    alpha_p, trail = select_primary(grid, n_plan)
    (out / "primary_selection.md").write_text("# Pre-registered selection of the primary (alpha, delta)\n\n"
                                              + "\n".join(trail) + "\n")
    L: list[str] = ["# Power analysis: expected certified coverage (exact-binomial LTT, fixed sequence)", ""]
    L.append(f"Monte Carlo: {N_REPS} calibration draws per cell of the grid; seed {SEED}. "
             "Cells show **mean certified coverage (P[coverage > 0])**; coverage is the fraction of the "
             "deployment population answered under the certified threshold. Fixed-sequence start rule: "
             f"first grid point with c * n_cal >= {mult:g} * m0(alpha, delta) (chosen in Table D).")
    L.append("")

    # Table A: planning n, tau=0.5 (p0=0.55), alpha x AUROC, both deltas, binormal.
    for delta in DELTAS:
        L += [f"## A{'1' if delta == 0.10 else '2'}. Pooled {PLAN_SUBSET} (n_cal={n_plan}), p0=0.55 (tau=0.5), "
              f"binormal, delta={delta}", ""]
        L += ["| alpha | " + " | ".join(f"AUROC {a:.2f}" for a in AUROCS) + " | oracle cov @AUROC 0.80 |",
              "|---|" + "---|" * (len(AUROCS) + 1)]
        for alpha in ALPHAS:
            cells_ = [fmt_cov(_lookup(grid, p0=0.55, auroc=a, shape="binormal", n_cal=n_plan,
                                      alpha=alpha, delta=delta)) for a in AUROCS]
            orc = _lookup(grid, p0=0.55, auroc=0.80, shape="binormal", n_cal=n_plan, alpha=alpha,
                          delta=delta)["oracle_cov"]
            L.append(f"| {alpha:.2f} | " + " | ".join(cells_) + f" | {orc:.2f} |")
        L.append("")

    # Table B: base error rate sensitivity at alpha_p, delta=0.1, planning n.
    L += [f"## B. Sensitivity to base error rate p0 (pooled {PLAN_SUBSET}, n_cal={n_plan}, alpha={alpha_p}, "
          f"delta={PRIMARY_DELTA})", ""]
    L += ["| p0 | shape | " + " | ".join(f"AUROC {a:.2f}" for a in AUROCS) + " |",
          "|---|---|" + "---|" * len(AUROCS)]
    for p0 in P0S:
        for shape in GRID_SHAPES:
            cells_ = [fmt_cov(_lookup(grid, p0=p0, auroc=a, shape=shape, n_cal=n_plan, alpha=alpha_p,
                                      delta=PRIMARY_DELTA)) for a in AUROCS]
            L.append(f"| {p0:.2f} | {shape} | " + " | ".join(cells_) + " |")
    L.append("")

    # Table C: subsets and Mondrian cells at the primary, AUROC 0.7/0.8/0.9, p0 = 0.55 and 0.65.
    L += [f"## C. Calibration population and Mondrian cells (alpha={alpha_p}, delta={PRIMARY_DELTA}, binormal)", ""]
    L += ["| subset | cell | n_cal | p0=0.55 AUROC 0.70 | 0.80 | 0.90 | p0=0.65 AUROC 0.70 | 0.80 | 0.90 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for subset in SUBSETS_FOR_GRID:
        for cell in ["POOLED", "CT", "MRI", "XR+MG", "ENDO+DERM+FUNDUS+OCT", "PATH", "US"]:
            n = nv[(subset, cell)]
            vals = [fmt_cov(_lookup(grid, p0=p0, auroc=a, shape="binormal", n_cal=n, alpha=alpha_p,
                                    delta=PRIMARY_DELTA)) for p0 in [0.55, 0.65] for a in [0.70, 0.80, 0.90]]
            L.append(f"| {subset} | {cell} | {n} | " + " | ".join(vals) + " |")
    L.append("")

    # Table D: start rule / Bonferroni comparison.
    L += ["## D. Design choice: fixed-sequence start multiplier vs Bonferroni (mean certified coverage, "
          "averaged over the design scenarios)", ""]
    agg = (design.groupby("method")[["mean_cov", "p_cov_pos", "true_viol"]].mean()
           .sort_values("mean_cov", ascending=False))
    L += ["| method | mean cov | mean P(cov>0) | mean true violation |", "|---|---|---|---|"]
    for m, r in agg.iterrows():
        L.append(f"| {m} | {r['mean_cov']:.3f} | {r['p_cov_pos']:.3f} | {r['true_viol']:.4f} |")
    L += ["", f"Chosen start multiplier: **{mult:g}**.", ""]
    by_n = design.pivot_table(index="n_cal", columns="method", values="mean_cov", aggfunc="mean")
    L += ["Mean certified coverage by n_cal:", "",
          "| n_cal | " + " | ".join(by_n.columns) + " |", "|---|" + "---|" * len(by_n.columns)]
    for n, r in by_n.iterrows():
        L.append(f"| {n} | " + " | ".join(f"{v:.3f}" for v in r.values) + " |")
    L.append("")

    # Table E: tau alternatives at the planning n.
    L += [f"## E. Alternative tau (pooled {PLAN_SUBSET}, n_cal={n_plan}, delta={PRIMARY_DELTA}, binormal)", "",
          "| tau (p0) | alpha | AUROC 0.70 | 0.80 | 0.90 |", "|---|---|---|---|---|"]
    for tau, p0 in [(0.3, 0.50), (0.5, 0.55), (0.7, 0.70)]:
        for alpha in [0.10, 0.20, 0.30]:
            vals = [fmt_cov(_lookup(grid, p0=p0, auroc=a, shape="binormal", n_cal=n_plan, alpha=alpha,
                                    delta=PRIMARY_DELTA)) for a in [0.70, 0.80, 0.90]]
            L.append(f"| {tau} ({p0:.2f}) | {alpha:.2f} | " + " | ".join(vals) + " |")
    L.append("")

    # Table F: validity.
    z = (grid["true_viol"] - grid["delta"]) / np.sqrt(grid["delta"] * (1 - grid["delta"]) / N_REPS)
    big = grid[grid["mean_cov"] > 0.05]
    L += ["## F. Validity of the simulated procedure", "",
          f"True violation rate P(R(lambda_hat) > alpha) over all {len(grid)} configurations: largest excess over "
          f"delta in Monte Carlo standard errors z = {z.max():+.2f}; configurations with z > 3: {(z > 3).sum()}. "
          f"Among configurations with E[cov] > 0.05 the violation rate averages "
          f"{(big['true_viol'] / big['delta']).mean():.2f} x delta (LTT with exact binomial p-values is conservative).",
          ""]
    meas = grid[(grid["n_cal"] == n_plan) & (grid["shape"] == "binormal") & (grid["delta"] == PRIMARY_DELTA)
                & (grid["alpha"] == alpha_p)]
    L += [f"Measured violation rate with a finite deployment half (n_test = n_cal = {n_plan} volumes), "
          f"alpha={alpha_p}, delta={PRIMARY_DELTA}:", "",
          "| p0 | AUROC | true violation | measured violation |", "|---|---|---|---|"]
    for r in meas[meas["p0"].isin([0.55, 0.65])].itertuples():
        if r.auroc in (0.70, 0.80, 0.90):
            L.append(f"| {r.p0:.2f} | {r.auroc:.2f} | {r.true_viol:.3f} | {r.meas_viol:.3f} |")
    allm = grid[(grid["shape"] == "binormal") & (grid["delta"] == PRIMARY_DELTA) & (grid["mean_cov"] > 0.02)]
    L += ["", f"Across all binormal delta={PRIMARY_DELTA} configurations with E[cov] > 0.02: measured violation "
          f"median {allm['meas_viol'].median():.3f}, 90th percentile {allm['meas_viol'].quantile(0.9):.3f}, "
          f"max {allm['meas_viol'].max():.3f}.", ""]
    # Table G: certified risk at fixed coverage (key secondary endpoint).
    L += [f"## G. Certified selective risk at fixed coverage (pooled {PLAN_SUBSET}, n_cal={n_plan}, "
          f"p0=0.55, delta={PRIMARY_DELTA}, Bonferroni over {len(UCB_COVERAGES)} coverage levels)", "",
          "Cells: **median one-sided Clopper-Pearson upper bound** (true population risk).", "",
          "| coverage | shape | AUROC 0.70 | 0.80 | 0.90 |", "|---|---|---|---|---|"]
    for c in [0.10, 0.20, 0.30, 0.50, 1.00]:
        for shape in GRID_SHAPES:
            vals = []
            for a in [0.70, 0.80, 0.90]:
                r = _lookup(ucb, p0=0.55, auroc=a, shape=shape, delta=PRIMARY_DELTA, coverage=c)
                vals.append(f"{r['median_ucb']:.2f} ({r['true_risk']:.2f})")
            L.append(f"| {c:.2f} | {shape} | " + " | ".join(vals) + " |")
    nom = ucb["delta"] / len(UCB_COVERAGES)
    zu = (ucb["p_ucb_below_true"] - nom) / np.sqrt(nom * (1 - nom) / N_REPS)
    L += ["", f"Per-level miscoverage P(upper bound < true risk) must be <= delta/{len(UCB_COVERAGES)}: over "
          f"{len(ucb)} (configuration, level) checks the largest excess is z = {zu.max():+.2f} Monte Carlo s.e. "
          f"({(zu > 2).sum()} checks with z > 2, as expected by chance); the mean ratio to nominal is "
          f"{(ucb['p_ucb_below_true'] / nom).mean():.2f}. The exact (non-simulated) miscoverage of the bound at "
          f"n={n_plan}, risk 0.65, level {1 - PRIMARY_DELTA / len(UCB_COVERAGES):.3f} is "
          f"{exact_cp_miscoverage(n_plan, 0.65, 1 - PRIMARY_DELTA / len(UCB_COVERAGES)):.4f} "
          f"<= {PRIMARY_DELTA / len(UCB_COVERAGES):.3f}.", ""]
    # Table H: confidently-wrong fraction sweep.
    L += [f"## H. Sensitivity to the confidently-wrong fraction u (pooled {PLAN_SUBSET}, n_cal={n_plan}, "
          f"p0={PLAN_P0}, delta={PRIMARY_DELTA})", "",
          "Cells: mean certified coverage (P[coverage > 0]); u = fraction of errors whose score is drawn from "
          "the correct-item law.", "",
          "| u | alpha | AUROC 0.80 | 0.85 | 0.90 |", "|---|---|---|---|---|"]
    for u, _shape in USWEEP:
        for alpha in [0.20, 0.25, 0.30]:
            vals = [fmt_cov(_lookup(usweep, u=u, auroc=a, alpha=alpha))
                    if ((usweep["u"] == u) & np.isclose(usweep["auroc"], a)).any() else "unreachable"
                    for a in [0.80, 0.85, 0.90]]
            L.append(f"| {u:.2f} | {alpha:.2f} | " + " | ".join(vals) + " |")
    L.append("")
    (out / "power_summary.md").write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", type=Path, required=True, help="cell_counts.csv from cell_counts.py")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(args.cells)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    design = run_design(cells, rng)
    design.to_csv(args.out / "power_design.csv", index=False)
    mult = choose_start_mult(design)
    print(f"design done in {time.time() - t0:.0f}s; start multiplier = {mult:g}", flush=True)
    grid = run_grid(cells, mult, rng)
    grid.to_csv(args.out / "power_grid.csv", index=False)
    print(f"grid done in {time.time() - t0:.0f}s ({len(grid)} rows)", flush=True)
    ucb = run_ucb(cells, rng)
    ucb.to_csv(args.out / "power_ucb.csv", index=False)
    usweep = run_usweep(cells, mult, rng)
    usweep.to_csv(args.out / "power_usweep.csv", index=False)
    write_reports(cells, design, grid, ucb, usweep, mult, args.out)
    print((args.out / "primary_selection.md").read_text())


if __name__ == "__main__":
    main()
