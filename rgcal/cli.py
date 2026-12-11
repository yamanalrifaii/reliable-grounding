"""Command line: ``python -m rgcal {analyze,validate,min-n,feasibility}``.

Examples::

    python -m rgcal validate runs/medreasoner-soft-7b/r1 --items benchmark/items.jsonl
    python -m rgcal min-n --alpha 0.1 --delta 0.1
    python -m rgcal feasibility --subset clean_shared_strict --alpha 0.1 0.05 --delta 0.1
    python -m rgcal analyze --runs runs/medreasoner-soft-7b/r1 \\
        --scores runs/medreasoner-soft-7b/r1/scores.parquet \\
        --tau 0.5 --alpha 0.1 0.05 --delta 0.1 --R 200 --out results/rgcal --figures

The analysis plan's primary (Sec. 10.3: deployment-quantile grid started at
j0, start="top", floor(G_c/2) calibration volumes per cell; S_agree =
ms_greedy_mean_dice; rule V; split r seeded with 20261104 + r)::

    python -m rgcal analyze --runs runs/medreasoner-soft-7b/r1 \\
        --scores runs/medreasoner-soft-7b/r1/scores.parquet \\
        --subset clean_MedReasoner --tau 0.5 --alpha 0.2 --delta 0.1 \\
        --signals ms_greedy_mean_dice --mode one_per_cluster \\
        --groups pooled mondrian --R 200 --grid deployment \\
        --split-rounding floor --out results/primary

--items defaults to the packaged benchmark/items.jsonl with rule V (plan
Sec. 2.3) and the plan's subset columns; rule V is also applied to any
--items table that holds the overridden items (--no-rule-v: audit grouping).
Score rows are matched to runs on (model, run_id). analyze also writes the
Sec. 10.10 guarantees with other semantics (weaker.csv, weaker_summary.csv;
--no-weaker skips them, --no-crc / --no-ca skip one of the two). Without --grid deployment, analyze runs the rgcal
default (calibration-score grid, start="first_testable", min_accept_frac
0.1): the plan's sensitivity analysis. feasibility defaults to the plan's
start rule (--grid deployment, --start-mult 1.5); pass --grid calibration for
the default's rule.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

import pandas as pd

from .analysis import analyze, load_items
from .calibration import certifiability_table
from .ltt import PLAN_START_MULT
from .predictions import validate_run
from .pvalues import min_calibration_n
from .seeds import PLAN_SEED
from .weaker import PLAN_CA_LEVEL, PLAN_CRC_ALPHAS


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m rgcal", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="check a run directory against schema/predictions.md")
    v.add_argument("run_dir")
    v.add_argument("--items", default=None, help="benchmark item table (to check coverage of item ids)")
    v.add_argument("--no-masks", action="store_true", help="skip decoding the mask PNGs")
    v.add_argument("--max-errors", type=int, default=200)

    m = sub.add_parser("min-n", help="smallest accepted-set size that can certify")
    m.add_argument("--alpha", type=float, nargs="+", required=True)
    m.add_argument("--delta", type=float, nargs="+", required=True)

    f = sub.add_parser("feasibility", help="calibration units and tolerable failures per cell (no predictions needed)")
    f.add_argument("--items", default=None,
                   help="item table (group6 or modality, volume_group); default: packaged items.jsonl + rule V")
    f.add_argument("--alpha", type=float, nargs="+", required=True)
    f.add_argument("--delta", type=float, nargs="+", required=True)
    f.add_argument("--cal-frac", type=float, default=0.5)
    f.add_argument("--mode", choices=["item", "one_per_cluster"], default="one_per_cluster")
    f.add_argument("--subset", default=None, help="0/1 column of the item table, e.g. clean_shared_strict")
    f.add_argument("--no-rule-v", action="store_true", help="keep the table's own grouping (audit grouping)")
    f.add_argument("--group-col", default="group6")
    f.add_argument("--cluster-col", default="volume_group")
    f.add_argument("--grid", choices=["calibration", "deployment"], default="deployment",
                   help="start rule to check: 'deployment' (plan primary: n_cal >= start-mult * n_min) or "
                        "'calibration' (first_testable with --min-accept / --min-accept-frac)")
    f.add_argument("--start-mult", type=float, default=PLAN_START_MULT)
    f.add_argument("--min-accept", type=int, default=1, help="calibration grid only")
    f.add_argument("--min-accept-frac", type=float, default=0.0, help="calibration grid only")
    f.add_argument("--out", default=None, help="optional CSV path")

    a = sub.add_parser("analyze", help="selective-risk study over cached predictions")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--items", default=None,
                   help="item table; default: packaged items.jsonl + rule V and the plan's subset columns")
    a.add_argument("--no-rule-v", action="store_true", help="keep the item table's own grouping (audit grouping)")
    a.add_argument("--scores", required=True,
                   help="per-item greedy Dice table (item_id, dice[, model, run_id]); rows matched on (model, run_id)")
    a.add_argument("--tau", type=float, default=0.5)
    a.add_argument("--alpha", type=float, nargs="+", default=[0.1])
    a.add_argument("--delta", type=float, nargs="+", default=[0.1])
    a.add_argument("--signals", nargs="*", default=None)
    a.add_argument("--mode", nargs="+", default=["item", "one_per_cluster"],
                   choices=["item", "one_per_cluster"])
    a.add_argument("--groups", nargs="+", default=["pooled", "mondrian"],
                   choices=["pooled", "mondrian", "mondrian_bonferroni"])
    a.add_argument("--R", type=int, default=100)
    a.add_argument("--loss", choices=["binary", "continuous"], default="binary")
    a.add_argument("--cal-frac", type=float, default=0.5)
    a.add_argument("--seed", type=int, default=PLAN_SEED,
                   help="split r uses default_rng(seed + r), bootstrap b default_rng(seed + 10000 + b) (plan Sec. 5)")
    a.add_argument("--subset", default=None, help="0/1 column of the item table, e.g. clean_shared_strict")
    a.add_argument("--min-accept", type=int, default=None,
                   help="smallest accepted set the fixed sequence starts at (default: 1 for binary; for "
                        "continuous the HB size that can certify an empirical risk of alpha/2). Certified "
                        "coverage depends heavily on it; fix it before looking at the losses")
    a.add_argument("--min-accept-frac", type=float, default=None,
                   help="same as a fraction of the calibration units (default 0.1; calibration grid only)")
    a.add_argument("--grid", choices=["calibration", "deployment"], default="calibration",
                   help="'calibration': rgcal default (plan sensitivity); 'deployment': the plan's primary fixed "
                        "grid from the deployment half's score quantiles, started at j0, start='top'")
    a.add_argument("--start-mult", type=float, default=PLAN_START_MULT,
                   help="deployment grid: j0 is the first c_j = j/100 with c_j * n_cal >= start-mult * n_min")
    a.add_argument("--start", choices=["first_testable", "top"], default=None,
                   help="LTT start (calibration grid; the deployment grid always uses 'top')")
    a.add_argument("--procedure", choices=["fixed_sequence", "bonferroni", "uncorrected"], default=None,
                   help="LTT procedure (default fixed_sequence; 'uncorrected' is invalid, ablation only)")
    a.add_argument("--split-rounding", choices=["random", "floor"], default="random",
                   help="calibration volumes per cell: randomised rounding or floor(G_c/2) as in the plan")
    a.add_argument("--no-shift", action="store_true")
    a.add_argument("--no-weaker", action="store_true", help="skip CRC joint risk / Conformal Alignment (Sec. 10.10)")
    a.add_argument("--crc-alpha", type=float, nargs="+", default=list(PLAN_CRC_ALPHAS))
    a.add_argument("--ca-level", type=float, default=PLAN_CA_LEVEL)
    a.add_argument("--no-crc", action="store_true", help="skip CRC joint risk only")
    a.add_argument("--no-ca", action="store_true", help="skip Conformal Alignment only")
    a.add_argument("--no-multisample", action="store_true")
    a.add_argument("--n-boot", type=int, default=500)
    a.add_argument("--out", required=True)
    a.add_argument("--figures", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.cmd == "validate":
        errors = validate_run(args.run_dir, args.items, check_masks=not args.no_masks,
                              max_errors=args.max_errors)
        for e in errors:
            print(e)
        print(f"{len(errors)} problem(s)" if errors else "OK")
        return 1 if errors else 0
    if args.cmd == "min-n":
        for a in args.alpha:
            for d in args.delta:
                print(f"alpha={a:g} delta={d:g}: n_min={min_calibration_n(a, d)}")
        return 0
    if args.cmd == "feasibility":
        items = load_items(args.items, group_col=args.group_col, cluster_col=args.cluster_col,
                           subset=args.subset, rule_v=not args.no_rule_v)
        if args.grid == "deployment":
            rule: dict[str, Any] = {"start_mult": args.start_mult}
        else:
            rule = {"min_accept": args.min_accept, "min_accept_frac": args.min_accept_frac}
        table = certifiability_table(items["group"], items["cluster"], args.alpha, args.delta,
                                     cal_frac=args.cal_frac, mode=args.mode, **rule)
        with pd.option_context("display.width", 200, "display.max_rows", None):
            print(table.to_string(index=False))
        if args.out:
            table.to_csv(args.out, index=False)
        return 0
    res = analyze(
        args.runs, args.items, args.scores, tau=args.tau, alpha=args.alpha, delta=args.delta,
        signals=args.signals, mode=args.mode, groups=args.groups, R=args.R, loss=args.loss,
        cal_frac=args.cal_frac, seed=args.seed, subset=args.subset, shift=not args.no_shift,
        multisample=not args.no_multisample, n_boot=args.n_boot, out_dir=args.out,
        figures=args.figures, min_accept=args.min_accept, min_accept_frac=args.min_accept_frac,
        grid=args.grid, start_mult=args.start_mult, split_rounding=args.split_rounding,
        rule_v=not args.no_rule_v, weaker=not args.no_weaker,
        crc_alphas=() if args.no_crc else args.crc_alpha, ca_level=None if args.no_ca else args.ca_level,
        **{k: v for k, v in (("start", args.start), ("procedure", args.procedure)) if v is not None},
    )
    for note in res.notes:
        print("note:", note, file=sys.stderr)
    print(f"wrote results to {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
