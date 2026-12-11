"""Map Dice thresholds tau to plausible base error rates P(Dice < tau).

No per-item Dice distribution for MedReasoner on U-MRG-14K is public; only the
mean (0.3778 for MedReasoner-Soft-7B with MedSAM2 and box+points prompts,
paper Table 3/4; 0.3351 for Hard). This script brackets P(Dice < tau) with two
families of distributions whose mean matches a target mean Dice:

* ``mixture``: a "miss" component (wrong structure; Dice ~ Beta with mean
  0.03) and a "hit" component (right structure; Beta with mean mu_hit and
  concentration kappa). The mixing weight is solved from the target mean.
  Reasoning-grounding failures are dominated by wrong-target answers, so this
  bimodal family is the planning family.
* ``unimodal``: a single Beta with the target mean and concentration kappa.

Target means: 0.378 (reported, full test), 0.34 and 0.30 (plausible values on
contamination-clean items if leakage inflated the full-test number).

Usage::

    .venv/bin/python -I docs/power/dice_scenarios.py --out docs/power/outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TAUS: list[float] = [0.1, 0.3, 0.5, 0.7, 0.9]
TARGET_MEANS: list[float] = [0.378, 0.34, 0.30]
MISS_MEAN: float = 0.03
MISS_KAPPA: float = 20.0


def beta_ab(mean: float, kappa: float) -> tuple[float, float]:
    """Beta(a, b) parameters from mean and concentration kappa = a + b."""
    return mean * kappa, (1.0 - mean) * kappa


def mixture_cdf(tau: float, target_mean: float, mu_hit: float, kappa: float) -> tuple[float, float]:
    """P(Dice < tau) and the miss weight for the miss/hit mixture with the given mean."""
    w_hit = (target_mean - MISS_MEAN) / (mu_hit - MISS_MEAN)
    if not 0.0 < w_hit < 1.0:
        return float("nan"), float("nan")
    a_m, b_m = beta_ab(MISS_MEAN, MISS_KAPPA)
    a_h, b_h = beta_ab(mu_hit, kappa)
    p = (1 - w_hit) * stats.beta.cdf(tau, a_m, b_m) + w_hit * stats.beta.cdf(tau, a_h, b_h)
    return float(p), float(1 - w_hit)


def build_table() -> pd.DataFrame:
    """All scenarios x tau."""
    rows: list[dict[str, object]] = []
    for mean in TARGET_MEANS:
        for mu_hit in [0.65, 0.75, 0.85]:
            for kappa in [4.0, 8.0, 16.0]:
                for tau in TAUS:
                    p, w_miss = mixture_cdf(tau, mean, mu_hit, kappa)
                    rows.append(
                        {"family": "mixture", "mean_dice": mean, "mu_hit": mu_hit, "kappa": kappa,
                         "miss_weight": round(w_miss, 3), "tau": tau, "p_err": round(p, 3)}
                    )
        for kappa in [1.0, 2.0, 4.0]:
            a, b = beta_ab(mean, kappa)
            for tau in TAUS:
                rows.append(
                    {"family": "unimodal", "mean_dice": mean, "mu_hit": np.nan, "kappa": kappa,
                     "miss_weight": np.nan, "tau": tau, "p_err": round(float(stats.beta.cdf(tau, a, b)), 3)}
                )
    return pd.DataFrame(rows)


def summary_markdown(df: pd.DataFrame) -> str:
    """Range of P(Dice < tau) per family x mean x tau."""
    lines = ["# Base error rate P(Dice < tau) implied by the reported mean Dice", ""]
    lines.append(
        "Ranges are min-max over the shape parameters of each family "
        "(mixture: mu_hit in {0.65, 0.75, 0.85}, kappa in {4, 8, 16}; unimodal Beta: kappa in {1, 2, 4})."
    )
    lines += ["", "| family | mean Dice | " + " | ".join(f"tau={t}" for t in TAUS) + " |",
              "|---|---|" + "---|" * len(TAUS)]
    for fam in ["mixture", "unimodal"]:
        for mean in TARGET_MEANS:
            part = df[(df["family"] == fam) & (df["mean_dice"] == mean)]
            cells = []
            for t in TAUS:
                v = part[part["tau"] == t]["p_err"].dropna()
                cells.append(f"{v.min():.2f}-{v.max():.2f}")
            lines.append(f"| {fam} | {mean:.3f} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Planning values used by power_ltt.py: tau = 0.5 -> p0 = 0.55 (mixture, reported mean);",
        "pessimistic p0 = 0.65 (clean items, mean Dice ~0.30-0.34); tau = 0.3 -> p0 = 0.50; tau = 0.7 -> p0 = 0.70.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = build_table()
    df.to_csv(args.out / "tau_to_base_error.csv", index=False)
    md = summary_markdown(df)
    (args.out / "tau_to_base_error.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
