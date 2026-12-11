# Pending: plan clarifications from the rgcal integration fixes

Written 2026-11-04, before any GPU run. No model output exists, and no real cache has been read. Nothing here changes the plan: the code follows `docs/analysis_plan.md` v1.0 as written. Where the plan is silent or ambiguous, the code makes the choice below and keeps it configurable. Each item needs your approval before it is appended to §16 (or rejected).

The code changes are listed in `docs/STATUS.md` section 2, items 1–7. They are in `rgcal/` (`seeds.py`, `weaker.py`, `shift.py`, `evaluate.py`, `analysis.py`, `cli.py`), `benchmark/items.py` and `benchmark/gt.py`.

## A. Seeds (§5): the code now matches the wording; three details the plan does not fix

The code now does exactly what §5 says:
- split r uses `default_rng(20261104 + r)` (`rgcal.split_rng`);
- bootstrap replicate b uses `default_rng(20261104 + 10_000 + b)` (`rgcal.bootstrap_rng`, used by `cluster_bootstrap`, which is the AURC CI in `analyze`).

The two families are disjoint for R ≤ 10,000. Split 0 therefore no longer equals the bootstrap stream. No amendment is needed. Three clarifications are proposed:

1. **Order of draws within split r's stream.** The plan does not specify it. The code's order:
   - the volume split, one permutation per group6 stratum, strata in sorted label order;
   - the one-item-per-calibration-volume draw;
   - the Conformal Alignment test batch (§10.10);
   - the random-signal scores.

   For Mondrian, each cell's one-per-volume draw follows the split, in cell order. For H6c, the order is: target split, source split, shift-arm draw, within-arm draw.
2. **The same split seeds for every split study.** The primary, Mondrian, LOCO, H6c and CRC/CA all use split r = `20261104 + r`, as §5 says for "split r". CRC/CA therefore use the very same calibration units as the pooled LTT certificate, as §10.10 requires ("same calibration units and splits").
3. **Nested bootstrap (§13; not yet implemented).** Proposal:
   - outer replicate b resamples volumes with `default_rng(20261104 + 10_000 + b)`;
   - its 50 inner splits use the split seeds r = 0..49 on the resampled data;
   - `split_on=<original volume id>` keeps all copies of a volume on one side, and the copies serve as the calibration units. `evaluate_splits`, `shift_splits` and `evaluate_weaker_guarantees` already accept `split_on`.

## B. H6c (§11.4): the operating-point fallback is ambiguous

The design is implemented exactly (`rgcal.h6c_splits`, `rgcal.shift_splits`):
- the target is split 50/50, stratified by group6;
- shift arm: one item per volume from half the source volumes (n = 171);
- within-target arm: the target-calibration half (n = 110);
- the grid comes from the target-deployment half, started at each arm's own j0 (c = 0.10 and 0.15);
- both arms are applied to the same deployment half.

The populations reproduce §2.6: 571/343 → 571/223, with 35 shared groups dropped within the population. Points to confirm:

1. **"if the source certifies < 0.05 coverage even at α = 0.30"** does not say which coverage. Two readings:
   - (a) the shift arm's mean certified coverage on the target-deployment half;
   - (b) the source population's own primary C̄, calibrating and deploying within the 6K half.

   **Proposal: (a).** It mirrors the H3 fallback, which uses the C̄ of the procedure under test. The code computes it as `coverage_cw_mean` of `arm == "shift"` in `summarize_shift_splits`, at each α. Reading (b) can be computed with `evaluate_splits` on the 6K items. The resulting rule: take the smallest α in {0.20, 0.25, 0.30} with C̄_shift ≥ 0.05; otherwise use the fixed coverage c = 0.20 (`fixed_coverage=0.2`).
2. **Level of "the source arm's U_{0.20}".** H5 and H6c cite U_{0.20} without a level. §10.7 defines U_c at confidence 1 − δ/10, and the code uses that (`ucb_delta=None` → δ/10). The alternative is a single bound at 1 − δ, which would be tighter. Please confirm δ/10.
3. **E^shift at fixed coverage.** The code uses the mean over splits of (realised target risk − that split's U_c of the arm). Both arms use the same rule λ_c, so they share the realised risk.
4. **Splits in which an arm answers nothing.** These are skipped when averaging E, as in H5's rule ("contribute nothing"); `n_answered` is reported. The H6c text does not say this explicitly.
5. **E^shift − E^within.** The code reports the difference of the two E's (`arm == "shift_minus_within"`), each averaged over its own answered splits. Its CI comes from the nested bootstrap, which is not written yet.
6. **KS diagnostic.** `rgcal.score_shift_ks` is a two-sample KS test on the finite item-level scores of the source and the target. Its p-value is descriptive because items are clustered. The forced-abstention shares are reported separately. The plan does not fix the unit.

## C. Guarantees with other semantics (§10.10)

Implemented in `rgcal.evaluate_weaker_guarantees` and run by `analyze` (`weaker`, `weaker_summary`). Points to confirm:

1. **p̂0 in the random-abstention baseline α_J / p̂0.** The code uses the deployment half's volume-weighted error rate in each split. It includes forced abstentions, which fail, and the result is capped at 1 (`random_baseline_coverage`). The calibration units' rate is also reported (`base_error_cal`).
2. **Empirical random-signal arm.** This is an addition. Both procedures are also run with a Uniform(0, 1) signal on the same units, with forced abstentions kept at −∞ (`random_*` columns). It is descriptive and is reported next to the formula. Proposal: show both in the box.
3. **Forced abstentions.** Neither CRC nor Conformal Alignment answers an item without a non-empty mask (§6.2, the deployed rule).
   - CRC: this can only lower the joint risk, whatever the loss of the items removed, so the guarantee is unchanged. CRC's "answer everything" candidate still counts their losses, which is conservative.
   - CA: the forced abstentions are dropped from Benjamini-Hochberg's selection. Dropping selected items lowers the FDP only if they fail. They do with the plan's scorer (no mask gives Dice 0), so the guarantee is unchanged. `evaluate_weaker_guarantees` warns if a forced abstention has Dice ≥ τ.
   - *Correction (2026-11-04, review 2).* An earlier version of this item and of `rgcal/weaker.py` said the same of every score −∞. `to_confidence` also maps a **missing signal** (NaN) to −∞, on items that have a mask and may succeed. Dropping those after BH can push the FDP above its level: 0.32 at level 0.20 in a synthetic case where half the items have a missing signal and never fail and the base error is 0.17. This happens only when the calibration null fraction is below the CA level. At the plan's p0 ≈ 0.55 the filter never acts. The code now drops only the true forced abstentions: `analyze` passes its `forced_abstention` column as `forced=`. Items whose signal is missing keep BH's selection. They have the largest p-value, so BH selects them only when it selects the whole batch. CRC still never answers them. In the random-signal arm only the forced items keep −∞. No plan change is proposed.
4. **CRC candidate thresholds.** §10.10 names `rgcal.crc_joint_threshold`, whose candidates are the distinct calibration scores; the code uses it as written. The power simulation (`decision_tree_power.py`, Table N) used the coverage grid instead, so the realised numbers can differ slightly from Table N. No change is proposed.
5. **Loss.** CRC and CA always use 1{Dice < τ}, also in the continuous-loss sensitivity analysis, because §10.10 defines both on this event.

## D. Code note: H6 (LOCO) in `analyze(shift=True)` does not follow the plan's design

This is not a plan question. `rgcal.leave_one_group_out` deploys on all items of the held-out cell, with the grid built from all of them. §11.4 says "deploy on the deployment half of g". The exact design is available as

```python
shift_splits(..., roles=np.where(groups == g, "target", "source"), within=False)
```

which is tested. `analyze`'s `shift` output is unchanged and documented as descriptive, because `examples/` and `tests/test_integration.py` (outside rgcal) depend on its schema. Proposal: the H6 analysis uses `shift_splits`.

## E. Defaults to note (no change proposed)

- `evaluate_splits` / `analyze` keep `rounding` / `split_rounding = "random"` as their default. The plan's primary needs `"floor"`, and callers must pass it, as the README commands do. `h6c_splits` / `shift_splits` default to `"floor"`.
- **Rule V is now the default everywhere in rgcal** (`load_items`, `analyze`, the CLI, `h6c_population`), and also when `benchmark/items.jsonl` is passed directly. `rule_v=False` / `--no-rule-v` gives the audit grouping (the §9.2 sensitivity analysis). `items.jsonl` is unchanged; its hash still matches the manifest, and a test checks this.
