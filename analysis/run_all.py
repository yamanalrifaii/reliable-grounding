"""Single entry point: every pre-registered analysis, table and figure of the paper (plan Sec. 15).

Usage (reads run directories, so run it isolated)::

    .venv/bin/python -I -m analysis.run_all --runs runs/medreasoner-soft-7b/soft-full-k8 \\
        runs/medreasoner-hard-7b/hard-full-k8 runs/medplib-7b-2e/greedy-v1 runs/lisa-7b-v1/greedy-v1 \\
        runs/medsam2-oracle-box/full runs/biomedparse-oracle-text/full --out results/paper

Each run directory must hold ``scores.parquet`` from ``python -m benchmark.score``. Roles come from
the model names (:data:`analysis.data.MODEL_ROLES`); ``medreasoner-soft-7b`` is required for
pillars 2-3. Citrus-V enters H2 / H7 only with ``--include-citrus`` (plan Sec. 3.2). Runs with
``image_variant = "colour-restored"`` feed the colour analysis only (Sec. 9.4).

Outputs in ``--out``:

* ``decisions.json`` - the branch (Sec. 14.1) and every hypothesis decision (H1-H7, H3b, H6b, H6c),
  with the statistics they rest on, the configuration, the runs and any step that failed;
* ``tables/*.csv`` - one file per table (``paper_map.csv`` maps them to the paper, Sec. 15);
* ``figures/*.png`` - Fig. 2 (both versions; the branch picks one) and Fig. 3;
* ``log.txt`` - progress and notes.

Sizes default to the plan's (R = 200 splits, nested bootstrap 500 x 50, B = 2,000, H3b B = 1,000);
``--quick`` shrinks them for a smoke test. Any size, seed or switch that differs from the plan's
(``--quick`` or an override) makes ``decisions.json`` say ``"pre_registered_sizes": false`` and
list the differences under ``"size_deviations"``. The exit code is 0 when every step ran, 1
otherwise.

BiomedParse is a reference reported only on its vocabulary-covered items (Sec. 3.1, 9.3): it is
left out of the full / ``clean_shared_strict`` rows of Table 2, the leakage benefit and the
target rankings, and appears in ``table2_biomedparse_subset.csv`` (mapped & ``clean_BiomedParse``,
next to the other models on the same items). The oracle is a reference too: it has Table 2 rows
but is never ranked. Items without a score row are listed in ``tables/missing_items.csv``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import pillar1 as P1
from . import pillar2 as P2
from . import pillar3 as P3
from . import whatif as W
from .data import (
    CLEAN_COLUMN,
    END_TO_END_ROLES,
    MEDREASONER_ROLES,
    RANKED_ROLES,
    ModelRun,
    analysis_items,
    describe_run,
    load_model_runs,
    missing_items,
    pillar2_table,
)
from .decisions import framing_branch, to_jsonable, write_decisions
from .engine import pooled_split_table, pooled_statistics, pooled_study
from .figures import fig2_frontier, fig2_risk_coverage, fig3_cells
from .plan import (
    ALPHA,
    B_BOOT,
    B_H3B,
    B_OUTER,
    DELTA,
    LEAKY_SUBSET,
    PLAN_SEED,
    PRIMARY_SUBSET,
    R_INNER,
    R_SPLITS,
    RANKING_SUBSET,
    SECONDARY_SUBSET,
    TAU,
)
from .signals import EXPLORATORY_SIGNALS, H4_FAMILY, PLAN_SIGNALS, PRIMARY_SIGNAL

__all__ = ["Config", "PAPER_MAP", "run_all", "main"]

#: Plan Sec. 15: paper element -> (content, plan section, output files).
PAPER_MAP: list[tuple[str, str, str, str]] = [
    ("Table 1", "Audit: mis-scaled targets, leakage per flag (package flags and rule V), clean subsets, colour "
     "(restorable items per subset, from the colour runs' items; rows kind=colour)", "§2",
     "tables/table1_audit.csv; tables/table1_mis_scaled.csv"),
    ("Table 2", "Dice / IoU / upstream pDice per model, full vs clean_shared_strict, CIs (+ oracle rows); "
     "BiomedParse on mapped & clean_BiomedParse only, next to the other models on the same items; H2 verdict", "§9",
     "tables/table2_metrics.csv; tables/table2_biomedparse_subset.csv; tables/h2_models.csv; tables/h2_pairs.csv"),
    ("Table 3", "Certified coverage and U_0.20 per signal at the primary; H4", "§10.6-§11.2",
     "tables/table3_signals.csv; tables/h4.csv"),
    ("Fig. 1", "Pipeline diagram (not data-driven; drawn by hand)", "§10.3", "-"),
    ("Fig. 2", "Branch A: risk-coverage with U_c; branches B/C: certified-coverage frontier with U_c inset",
     "§10.7, §10.8a", "figures/fig2_risk_coverage.png (A); figures/fig2_frontier.png (B/C)"),
    ("Fig. 3", "Per-cell excess risk: pooled vs Mondrian vs LOCO, H6c panel", "§11.3-§11.4", "figures/fig3_cells.png"),
    ("Box (B/C)", "CRC joint risk, Conformal Alignment FDR, random-signal baselines", "§10.10",
     "tables/weaker_summary.csv"),
    ("Supplement", "H1, H3, H3b, H6b, H6c companions, H7, unanimously wrong, secondary grid, leaky calibration, "
     "rgcal-default sensitivity, colour, what it would take, sensitivity analyses, small-cell pool (§12)", "§9-§14",
     "tables/*.csv"),
]


@dataclass
class Config:
    """Sizes and switches of a run of :func:`run_all` (defaults: the plan's)."""

    R: int = R_SPLITS
    B_outer: int = B_OUTER
    R_inner: int = R_INNER
    B: int = B_BOOT
    B_h3b: int = B_H3B
    w2_reps: int = W.W2_REPLICATES
    w3_reps: int | None = None
    seed: int = PLAN_SEED
    include_citrus: bool = False
    secondary_grid: bool = True
    quick: bool = False
    workers: int = 1

    def deviations(self) -> dict[str, dict[str, Any]]:
        """Fields that differ from the plan's sizes, seed and switches (``{field: {"plan", "used"}}``).
        ``workers`` (results do not depend on it) and ``include_citrus`` (Sec. 3.2) are not sizes."""
        plan = Config()
        out = {}
        for name in ("R", "B_outer", "R_inner", "B", "B_h3b", "w2_reps", "w3_reps", "seed", "secondary_grid"):
            if getattr(self, name) != getattr(plan, name):
                out[name] = {"plan": getattr(plan, name), "used": getattr(self, name)}
        if self.quick:
            out["quick"] = {"plan": False, "used": True}
        return out

    @classmethod
    def quick_config(cls, **kw: Any) -> "Config":
        base = {"R": 10, "B_outer": 8, "R_inner": 4, "B": 50, "B_h3b": 40, "w2_reps": 20, "w3_reps": 100,
                "secondary_grid": False, "quick": True}
        base.update(kw)
        return cls(**base)


class _Steps:
    """Runs named steps, logging progress and recording failures without aborting the rest."""

    def __init__(self, log: Callable[[str], None]) -> None:
        self.log = log
        self.errors: dict[str, str] = {}

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        t0 = time.time()
        self.log(f"[start] {name}")
        try:
            yield
        except Exception as exc:  # noqa: BLE001 - every failure is recorded and reported
            self.errors[name] = f"{type(exc).__name__}: {exc}"
            self.log(f"[FAILED] {name}: {exc}\n{traceback.format_exc()}")
        else:
            self.log(f"[done] {name} ({time.time() - t0:.1f} s)")


def _save(df: pd.DataFrame | None, path: Path) -> None:
    if df is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _by_role(runs: Sequence[ModelRun], include_citrus: bool, notes: list[str]) -> dict[str, ModelRun]:
    """Grey runs by role; unknown models and (unless included, Sec. 3.2) Citrus-V are left out."""
    out: dict[str, ModelRun] = {}
    for mr in runs:
        if mr.is_colour:
            continue
        if mr.role == "other" or (mr.role == "citrus" and not include_citrus):
            notes.append(f"{mr.label}: role {mr.role!r} not used by the confirmatory analyses")
            continue
        if mr.role in out:
            raise ValueError(f"two grey runs with role {mr.role!r}: {out[mr.role].label}, {mr.label}")
        out[mr.role] = mr
    return out


def run_all(run_dirs: Sequence[str | Path], out_dir: str | Path, config: Config | None = None, *,
            roles: dict[str, str] | None = None, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Run every analysis and write the outputs (module docstring). Returns the decision record."""
    cfg = config or Config()
    out = Path(out_dir)
    tdir, fdir = out / "tables", out / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    log_path = out / "log.txt"
    log_fh = log_path.open("w", encoding="utf-8")

    def emit(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        log_fh.write(line + "\n")
        log_fh.flush()
        if log is not None:
            log(line)

    steps = _Steps(emit)
    deviations = cfg.deviations()
    dec: dict[str, Any] = {
        "plan": "docs/analysis_plan.md v1.0 (frozen)", "config": asdict(cfg),
        "pre_registered_sizes": not deviations, "size_deviations": deviations,
        "notes": [],
    }
    runs = load_model_runs(run_dirs, roles=roles)
    dec["runs"] = [describe_run(r) for r in runs]
    roles_map = _by_role(runs, cfg.include_citrus, dec["notes"])
    items_v = analysis_items(rule_v=True)
    items_pkg = analysis_items(rule_v=False)
    soft = roles_map.get("soft")
    frames: dict[str, pd.DataFrame] = {}
    labels = {role: mr.label for role, mr in roles_map.items()}
    colour_runs = [r for r in runs if r.is_colour]

    with steps("completeness"):
        dec["completeness"] = {}
        miss_rows = []
        for mr in (r for r in runs if not r.is_colour):  # colour runs cover the restored items only
            miss = missing_items(mr, items_v)
            expected = mr.role == "biomedparse"  # unmapped items are not run (Sec. 3.2)
            dec["completeness"][mr.label] = {
                "role": mr.role, "n_items": int(len(items_v)), "n_missing": len(miss),
                "missing_expected": expected, "first_missing": miss[:10]}
            miss_rows += [{"model": mr.model, "run_id": mr.run_id, "role": mr.role, "item_id": i,
                           "expected": expected} for i in miss]
            if miss and not expected:
                dec["notes"].append(f"{mr.label}: {len(miss)} item(s) without a score row (incomplete run or "
                                    "persistent failures); scored as failures (Dice 0) in pillar 1 and as forced "
                                    "abstentions in pillars 2-3 (Sec. 6.2); IDs in tables/missing_items.csv")
        _save(pd.DataFrame(miss_rows, columns=["model", "run_id", "role", "item_id", "expected"]),
              tdir / "missing_items.csv")

    # ------------------------------------------------------------------ pillar 1
    with steps("table1"):
        restorable = None
        if colour_runs:
            restorable = sorted({str(i) for cr in colour_runs for i in cr.scores.index})
            dec["notes"].append("Table 1 colour rows: restorable set = items of the colour runs (accepted restored "
                                "items, Sec. 2.7/9.4); the restoration manifest is not in the package")
        else:
            dec["notes"].append("Table 1 colour rows not generated: no colour run and no restorable column in "
                                "items.jsonl (Sec. 2.7)")
        _save(P1.audit_table(items_v, items_pkg, restorable=restorable, restorable_label="colour_restored"),
              tdir / "table1_audit.csv")
        _save(P1.mis_scaled_table(items_v), tdir / "table1_mis_scaled.csv")

    with steps("table2"):
        for role, mr in roles_map.items():
            emits_box = "box_status" in mr.scores and bool((mr.scores["box_status"].fillna("missing") != "missing").any())
            mb = None if emits_box else P1.mask_box_iou(mr.run, items_v)
            frames[mr.label] = P1.metric_frame(mr.scores, items_v, box_iou_from_masks=mb)
        # BiomedParse only on its mapped items (Sec. 3.1, 9.3): not in the full / clean_shared_strict rows.
        main_frames = {lab: f for lab, f in frames.items() if lab != labels.get("biomedparse")}
        _save(P1.metric_table(main_frames, items_v, B=cfg.B, seed=cfg.seed), tdir / "table2_metrics.csv")
        if "biomedparse" in roles_map:
            mapped = items_v["item_id"].astype(str).isin(roles_map["biomedparse"].scores.index).to_numpy()
            mask = mapped & items_v["clean_BiomedParse"].astype(bool).to_numpy()
            _save(P1.metric_table(frames, items_v, ("full",), B=cfg.B, seed=cfg.seed, item_mask=mask,
                                  label="BiomedParse mapped & clean_BiomedParse"), tdir / "table2_biomedparse_subset.csv")

    if soft is not None:
        with steps("H1"):
            boxes = P1.h1_boxes(soft.run.records, items_v)
            dice_soft = frames.get(soft.label, P1.metric_frame(soft.scores, items_v))["dice"]
            tab, rec, sec = P1.h1(boxes, scores=soft.scores, dice=dice_soft, B=cfg.B, seed=cfg.seed)
            _save(tab, tdir / "h1_strata.csv")
            for k, v in sec.items():
                _save(v, tdir / f"h1_{k}.csv")
            dec["H1"] = rec

    ranked = [r for r in RANKED_ROLES if r in roles_map]
    if soft is not None and len(ranked) >= 2:
        with steps("H2"):
            mr_labels = [labels[r] for r in ranked if r in MEDREASONER_ROLES]
            dice = pd.DataFrame({labels[r]: frames[labels[r]]["dice"] for r in ranked})
            mt, pt, d2 = P1.h2(dice, items_v, primary=soft.label, medreasoner=mr_labels, B=cfg.B, seed=cfg.seed)
            _save(mt, tdir / "h2_models.csv")
            _save(pt, tdir / "h2_pairs.csv")
            dec["H2"] = d2
            sens: dict[str, Any] = {}
            items_inf = items_v.assign(clean_shared_inferred=items_v["clean_MedReasoner"].astype(bool)
                                       & items_v["clean_MedPLIB"].astype(bool)
                                       & ~items_v["unibiomed_dataset_exposed"].astype(bool))
            variants = [("audit_grouping", items_pkg, RANKING_SUBSET, dice),
                        ("S_video", items_v, "clean_shared_strict_novideo", dice),
                        ("inferred_shared_clean", items_inf, "clean_shared_inferred", dice),
                        ("medreasoner_own_clean", items_v, "clean_MedReasoner", dice)]
            if "hard" in ranked and len(ranked) >= 3:
                variants.append(("hard_excluded", items_v, RANKING_SUBSET, dice.drop(columns=[labels["hard"]])))
            for name, it, sub, dd in variants:
                mts, pts, ds = P1.h2(dd, it, primary=soft.label, medreasoner=[c for c in mr_labels if c in dd],
                                     subset=sub, B=cfg.B, seed=cfg.seed)
                _save(mts.assign(sensitivity=name), tdir / f"h2_sensitivity_{name}_models.csv")
                _save(pts.assign(sensitivity=name), tdir / f"h2_sensitivity_{name}_pairs.csv")
                sens[name] = {"decision": ds["decision"], "subset": sub, "n_items_clean": ds["n_items_clean"]}
            dec["H2"]["sensitivity"] = sens
            dec["notes"].append("H2 sensitivity 'MedPLIB threshold 0.5 / fallback as no mask' needs the alternative "
                                "MedPLIB masks scored; not computed by run_all")

        with steps("pillar1_mechanism"):
            # Ranked models only (Sec. 9.2); the oracle is an unranked reference row of the target
            # rankings; BiomedParse is reported only on its mapped items (Sec. 9.3), so neither here.
            rows = []
            for role in ranked:
                mr = roles_map[role]
                lb = P1.leakage_benefit(frames[mr.label]["dice"], items_v, CLEAN_COLUMN.get(role), B=cfg.B, seed=cfg.seed)
                rows.append({"model": mr.label, "role": role, "clean_subset": CLEAN_COLUMN.get(role), **lb})
            _save(pd.DataFrame(rows), tdir / "h2_leakage_benefit.csv")
            tr_frames = {labels[r]: frames[labels[r]] for r in (*ranked, "oracle") if r in roles_map}
            _save(P1.target_rankings(tr_frames, items_v, ranked=[labels[r] for r in ranked]),
                  tdir / "h2_target_rankings.csv")

    if soft is not None and "oracle" in roles_map:
        with steps("oracle_gap"):
            _save(P1.oracle_gap(frames[soft.label]["dice"], frames[labels["oracle"]]["dice"], items_v, B=cfg.B,
                                seed=cfg.seed), tdir / "oracle_gap.csv")

    if colour_runs:
        with steps("colour"):
            pairs = {}
            for cr in colour_runs:
                grey = next((g for g in runs if not g.is_colour and g.model == cr.model), None)
                if grey is None:
                    continue
                pairs[cr.model] = (P1.metric_frame(cr.scores, items_v)["dice"].reindex(cr.scores.index),
                                   P1.metric_frame(grey.scores, items_v)["dice"])
            sets = {"primary: restorable & clean_shared_strict": items_v["clean_shared_strict"].astype(bool).to_numpy(),
                    "secondary: all restorable": np.ones(len(items_v), dtype=bool)}
            _save(P1.colour_differences(pairs, items_v, sets, B=cfg.B, seed=cfg.seed), tdir / "colour.csv")

    # ------------------------------------------------------------------ pillars 2-3
    if soft is None:
        dec["notes"].append("no medreasoner-soft-7b run: pillars 2-3 not run")
    else:
        _pillars_23(soft, roles_map, labels, items_v, cfg, dec, steps, tdir, fdir, emit)

    with steps("paper_map"):
        _save(pd.DataFrame(PAPER_MAP, columns=["paper_element", "content", "plan_section", "files"]),
              out / "paper_map.csv")
    dec["errors"] = steps.errors
    dec["notes"] += [n for mr in runs for n in mr.notes]
    write_decisions(dec, out / "decisions.json")
    emit(f"decisions written to {out / 'decisions.json'}; {len(steps.errors)} failed step(s)")
    log_fh.close()
    return to_jsonable(dec)


def _pillars_23(soft: ModelRun, roles_map: dict[str, ModelRun], labels: dict[str, str], items_v: pd.DataFrame,
                cfg: Config, dec: dict[str, Any], steps: _Steps, tdir: Path, fdir: Path,
                emit: Callable[[str], None]) -> None:
    """Pillars 2 and 3 for MedReasoner-Soft (plan Sec. 10-11, 14)."""
    state: dict[str, Any] = {}
    with steps("pillar2_table"):
        table = pillar2_table(soft, items_v, notes=soft.notes)
        pop = P2.make_population(table, PRIMARY_SUBSET, [*PLAN_SIGNALS, *EXPLORATORY_SIGNALS])
        dec["signals_available"] = list(pop.conf)
        dec["signals_unavailable"] = [s for s in (*PLAN_SIGNALS, *EXPLORATORY_SIGNALS) if s not in pop.conf]
        if PRIMARY_SIGNAL not in pop.conf:
            raise ValueError("S_agree is unavailable: the primary run needs K sampled chains")
        state["ok"] = True
    if not state.get("ok"):
        return
    cert_signals = [s for s in PLAN_SIGNALS if s in pop.conf]
    n_cal = int((pd.Series(pop.clusters).groupby(pop.groups).nunique() // 2).sum())

    with steps("primary"):
        arr = P2.run_primary(pop, cert_signals, R=cfg.R, seed=cfg.seed)
        state["arr"] = arr
        _save(pooled_split_table(arr), tdir / "primary_splits.csv")
        _save(pooled_split_table(arr, mondrian=True), tdir / "mondrian_splits.csv")
        st = pooled_statistics(arr)
        si = arr.signals.index(PRIMARY_SIGNAL)
        cbar = {a: float(st["cbar"][si, i]) for i, a in enumerate(arr.alphas)}
        op = P2.operating_point(cbar)
        state["op"] = op
        a0 = arr.alphas.index(ALPHA)
        endp = {s: {"C_bar": float(st["cbar"][i, a0]), "f_plus": float(st["fplus"][i, a0])}
                for i, s in enumerate(arr.signals)}
        others = {s: v for s, v in endp.items() if s in H4_FAMILY and s != PRIMARY_SIGNAL}
        rerun: dict[str, dict[str, float]] = {}
        fb = framing_branch(endp[PRIMARY_SIGNAL], others)
        if fb["selected_signal"]:
            sel = fb["selected_signal"]
            a5 = pooled_study({sel: pop.conf[sel]}, pop.dice, pop.clusters, pop.groups, alphas=(ALPHA,), delta=DELTA / 5,
                              R=cfg.R, seed=cfg.seed, cells=pop.cells)
            s5 = pooled_statistics(a5)
            rerun[sel] = {"C_bar": float(s5["cbar"][0, 0]), "f_plus": float(s5["fplus"][0, 0])}
            fb = framing_branch(endp[PRIMARY_SIGNAL], others, rerun)
        dec["primary"] = {"signal": PRIMARY_SIGNAL, "population": PRIMARY_SUBSET, "tau": TAU, "alpha": ALPHA,
                          "delta": DELTA, "R": arr.R, "n_items": int(len(pop.table)), "n_volumes": pop.n_volumes,
                          "n_cal": int(arr.n_units[0]), **endp[PRIMARY_SIGNAL],
                          "risk_answered_mean": float(st["risk_answered"][si, a0]),
                          "v_hat": float(st["vhat"][si, a0]), "C_bar_by_alpha": cbar,
                          "other_signals_at_primary": others, "delta5_rerun": rerun}
        dec["branch"] = fb["branch"]
        dec["decision_tree"] = fb
        dec["operating_point"] = op

    arr = state.get("arr")
    op = state.get("op", {"kind": "ltt", "alpha": ALPHA})
    boot = None
    boot_alphas = tuple(dict.fromkeys([ALPHA] + ([float(op["alpha"])] if op.get("kind") == "ltt" else [])))
    if arr is not None:
        with steps("nested_bootstrap_primary"):
            boot = P2.pooled_bootstrap(pop, cert_signals, alphas=boot_alphas, B=cfg.B_outer, R_inner=cfg.R_inner,
                                       seed=cfg.seed, workers=cfg.workers, progress=lambda b, n: emit(f"  bootstrap {b}/{n}")
                                       if b % 50 == 0 or b == n else None)
            dec["primary"]["C_bar_ci"] = list(P2._ci(boot, "cbar", (cert_signals.index(PRIMARY_SIGNAL),
                                                                     boot_alphas.index(ALPHA))))

        with steps("table3_ucb_frontier"):
            et = P2.endpoint_table(arr, boot, cert_signals, boot_alphas)
            _save(et, tdir / "endpoints_all_alphas.csv")
            _save(et[et["alpha"] == ALPHA], tdir / "table3_signals.csv")
            _save(P2.cell_table(arr), tdir / "cells.csv")
            ut = P2.ucb_table(arr, boot, cert_signals)
            _save(ut, tdir / "key_secondary_ucb.csv")
            bt, ct = P2.frontier_tables(arr, boot, cert_signals)
            _save(bt, tdir / "frontier_bounds.csv")
            _save(ct, tdir / "frontier_cstar.csv")
            us, fs = P2.bound_split_tables(arr)
            _save(us, tdir / "key_secondary_ucb_splits.csv")
            _save(fs, tdir / "frontier_splits.csv")
            u20 = ut[(ut["signal"] == PRIMARY_SIGNAL) & np.isclose(ut["coverage"], 0.20)]
            dec["key_secondary"] = {"U_0.20_mean": float(u20["U_mean"].iloc[0]),
                                    "U_0.20_ci": [float(u20.get("U_mean_ci_low", pd.Series([np.nan])).iloc[0]),
                                                  float(u20.get("U_mean_ci_high", pd.Series([np.nan])).iloc[0])]}
            cs = ct[ct["signal"] == PRIMARY_SIGNAL]
            dec["frontier"] = {f"tau={r.tau:g},alpha={r.alpha:g}": r.cstar_mean for r in cs.itertuples()}
            curves = P2.risk_coverage_curves(pop, list(pop.conf))
            _save(curves, tdir / "risk_coverage_curves.csv")
            fig2_risk_coverage(curves, ut, fdir / "fig2_risk_coverage.png", alpha=ALPHA)
            fig2_frontier(bt, ut, fdir / "fig2_frontier.png")
            dec["figure2"] = "fig2_risk_coverage.png" if dec.get("branch") == "A" else "fig2_frontier.png"

        with steps("H3"):
            dec["H3"] = P2.h3(arr, op)
        with steps("H3b"):
            conf = pop.conf[PRIMARY_SIGNAL]
            a_op = float(op["alpha"]) if op["kind"] == "ltt" else None
            t3b = P2.h3b(conf, pop.loss, pop.clusters, n_cal=n_cal, alpha=a_op, B=cfg.B_h3b, seed=cfg.seed)
            _save(t3b, tdir / "h3b.csv")
            dec["H3b"] = P2.h3b_decision(t3b)

        if boot is not None:
            with steps("H4"):
                t4, d4 = P3.h4(arr, boot, cert_signals, boot_alphas)
                _save(t4, tdir / "h4.csv")
                dec["H4"] = d4
            with steps("H5"):
                t5, d5 = P3.h5(pop, arr, boot, cert_signals, boot_alphas, op)
                state["h5"] = t5
                _save(t5, tdir / "h5_cells.csv")
                dec["H5"] = d5

    with steps("small_cell_pool"):
        tp, dp = P3.small_cell_pool(pop, R=cfg.R, seed=cfg.seed)
        _save(tp, tdir / "small_cell_pool.csv")
        dec["small_cell_pool"] = dp

    with steps("H6"):
        t6, d6 = P3.h6_loco(pop, op, arr=arr, R=cfg.R, B=cfg.B_outer, R_inner=cfg.R_inner, seed=cfg.seed, progress=emit,
                            workers=cfg.workers)
        state["h6"] = t6
        _save(t6, tdir / "h6_loco.csv")
        dec["H6"] = d6
        _save(P3.h6_secondary(pop, op, R=cfg.R, seed=cfg.seed), tdir / "h6_secondary_ct_mri.csv")
    with steps("H6b"):
        rec6b, arrs = P3.h6b(table, op, R=cfg.R, B=cfg.B_outer, R_inner=cfg.R_inner, seed=cfg.seed, workers=cfg.workers)
        dec["H6b"] = rec6b
        _save(pd.DataFrame(arrs).assign(split=np.arange(cfg.R)), tdir / "h6b_splits.csv")
    with steps("H6c"):
        rec6c, comp = P3.h6c(table, R=cfg.R, B=cfg.B_outer, R_inner=cfg.R_inner, seed=cfg.seed, workers=cfg.workers)
        state["h6c"] = rec6c
        dec["H6c"] = rec6c
        _save(comp, tdir / "h6c_companions.csv")
    with steps("figure3"):
        if "h5" in state:
            fig3_cells(state["h5"], state.get("h6"), state.get("h6c"), fdir / "fig3_cells.png")

    with steps("H7"):
        tables = {soft.label: table}
        for role in ("oracle", *END_TO_END_ROLES):
            if role in roles_map:
                mr = roles_map[role]
                tables[mr.label] = pillar2_table(mr, items_v, multisample=False, side_files=False, notes=mr.notes)
        e2e = [labels[r] for r in END_TO_END_ROLES if r in roles_map]
        refs = [labels["oracle"]] if "oracle" in roles_map else []
        t7, d7 = P3.h7(tables, primary=soft.label, end_to_end=e2e, references=refs, B=cfg.B, seed=cfg.seed)
        t7s, d7s = P3.h7(tables, primary=soft.label, end_to_end=e2e, references=refs, B=cfg.B, seed=cfg.seed,
                         all_items=True)
        _save(t7, tdir / "h7.csv")
        _save(t7s, tdir / "h7_sensitivity_all_items.csv")
        dec["H7"] = {**d7, "sensitivity_all_items": d7s["decision"]}

    with steps("unanimously_wrong"):
        uw = P3.unanimously_wrong(pop)
        _save(uw, tdir / "unanimously_wrong.csv")
        if len(uw):
            allrow = uw[uw["cell"] == "ALL"].iloc[0]
            dec["unanimously_wrong"] = {"rate": float(allrow["rate"]), "share_of_errors": float(allrow["share_of_errors"])}

    with steps("weaker_guarantees"):
        per, summ = P2.weaker_guarantees(pop, [s for s in H4_FAMILY if s in pop.conf], R=cfg.R, seed=cfg.seed)
        _save(per, tdir / "weaker_splits.csv")
        _save(summ, tdir / "weaker_summary.csv")

    with steps("sensitivity"):
        rows = []
        prim = [PRIMARY_SIGNAL]
        for name, subset, kw, forced in (("secondary population", SECONDARY_SUBSET, {}, True),
                                         ("leaky calibration (full)", LEAKY_SUBSET, {}, True),
                                         ("S-video", "clean_MedReasoner_novideo", {}, True),
                                         ("unstratified split", PRIMARY_SUBSET, {"stratify": False}, True),
                                         ("always answer", PRIMARY_SUBSET, {}, False)):
            pp = P2.make_population(table, subset, cert_signals, forced=forced, name=subset)
            a = P2.run_primary(pp, [s for s in cert_signals if s in pp.conf], alphas=(ALPHA,), R=cfg.R, seed=cfg.seed,
                               mondrian=False, **kw)
            rows.append(P2.endpoint_table(a).assign(analysis=name, population=subset))
        _save(pd.concat(rows, ignore_index=True), tdir / "sensitivity_pillar2.csv")
        _save(P2.rgcal_default(pop, prim + [s for s in cert_signals if s != PRIMARY_SIGNAL], R=cfg.R, seed=cfg.seed),
              tdir / "sensitivity_rgcal_default.csv")
        if "hard" in roles_map and roles_map["hard"].has_samples:
            ht = pillar2_table(roles_map["hard"], items_v, notes=roles_map["hard"].notes)
            hp = P2.make_population(ht, PRIMARY_SUBSET, cert_signals)
            ha = P2.run_primary(hp, alphas=(ALPHA,), R=cfg.R, seed=cfg.seed, mondrian=False)
            _save(P2.endpoint_table(ha).assign(model=roles_map["hard"].label), tdir / "hard_replication.csv")

    if cfg.secondary_grid:
        with steps("secondary_grid"):
            frames = []
            for subset in (PRIMARY_SUBSET, SECONDARY_SUBSET, LEAKY_SUBSET):
                pp = P2.make_population(table, subset, cert_signals, name=subset)
                frames.append(P2.secondary_grid(pp, [s for s in cert_signals if s in pp.conf], R=cfg.R, seed=cfg.seed))
            _save(pd.concat(frames, ignore_index=True), tdir / "secondary_grid.csv")

    with steps("signal_quality"):
        q = P2.signal_quality(pop, list(pop.conf), B=cfg.B, seed=cfg.seed)
        _save(q, tdir / "signal_quality.csv")
        state["quality"] = q

    with steps("what_it_would_take"):
        conf = pop.conf[PRIMARY_SIGNAL]
        w1 = W.w1_ceiling(conf, pop.loss, pop.clusters)
        w2t, w2 = W.w2_data_needed(conf, pop.loss, pop.clusters, B=cfg.w2_reps, seed=cfg.seed)
        _save(w2t, tdir / "w2_data_needed.csv")
        w3t, w3 = W.w3_signal_needed(w1["base_error_cw"], n_cal=n_cal, reps=cfg.w3_reps, seed=cfg.seed)
        _save(w3t, tdir / "w3_signal_needed.csv")
        q = state.get("quality")
        if q is not None and len(q):
            r = q[(q["signal"] == PRIMARY_SIGNAL) & (q["metric"] == "auroc")].iloc[0]
            w3["observed_auroc"] = {"estimate": float(r["estimate"]), "ci": [float(r["ci_low"]), float(r["ci_high"])]}
        if "h5" in state:
            _save(W.w4_cells(state["h5"]), tdir / "w4_cells.csv")
        dec["what_it_would_take"] = {"W1": w1, "W2": w2, "W3": w3,
                                     "reported_in_main_text": dec.get("branch") in ("B", "C")}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analysis.run_all", description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="run directories (each with scores.parquet)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--role", action="append", default=[], metavar="MODEL=ROLE",
                    help="override a model's role (soft, hard, medplib, lisa, citrus, oracle, biomedparse)")
    ap.add_argument("--include-citrus", action="store_true", help="Citrus-V met the inclusion rule of Sec. 3.2")
    ap.add_argument("--quick", action="store_true", help="tiny sizes for a smoke test (not the pre-registered run)")
    ap.add_argument("--R", type=int, help="splits (plan: 200)")
    ap.add_argument("--B-outer", type=int, help="nested bootstrap outer resamples (plan: 500)")
    ap.add_argument("--R-inner", type=int, help="nested bootstrap inner splits (plan: 50)")
    ap.add_argument("--B", type=int, help="cluster bootstrap replicates (plan: 2,000)")
    ap.add_argument("--B-h3b", type=int, help="H3b calibration draws (plan: 1,000)")
    ap.add_argument("--no-secondary-grid", action="store_true", help="skip the Sec. 10.8 grid")
    ap.add_argument("--workers", type=int, default=1,
                    help="processes for the nested bootstraps (results do not depend on it)")
    ap.add_argument("--seed", type=int, default=PLAN_SEED)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    kw: dict[str, Any] = {"seed": args.seed, "include_citrus": args.include_citrus, "workers": args.workers}
    for name in ("R", "B_outer", "R_inner", "B", "B_h3b"):
        v = getattr(args, name)
        if v is not None:
            kw[name] = v
    if args.no_secondary_grid:
        kw["secondary_grid"] = False
    cfg = Config.quick_config(**kw) if args.quick else Config(**kw)
    roles = dict(r.split("=", 1) for r in args.role)
    dec = run_all(args.runs, args.out, cfg, roles=roles, log=None if args.quiet else
                  (lambda m: print(m, file=sys.stderr, flush=True)))
    summary = {k: (dec.get(k) or {}).get("decision") if isinstance(dec.get(k), dict) else dec.get(k)
               for k in ("branch", "H1", "H2", "H3", "H3b", "H4", "H5", "H6", "H6b", "H6c", "H7")}
    print(json.dumps(summary, indent=2))
    return 1 if dec.get("errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
