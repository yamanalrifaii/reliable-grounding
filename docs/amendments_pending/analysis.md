# Pending: plan clarifications from the analysis code (`analysis/`)

Written 2026-11-04, before any GPU run. No model output exists. Nothing here changes the plan: `analysis/` follows `docs/analysis_plan.md` v1.0 as written. Where the plan is silent or ambiguous, the code makes the choice below. Each item needs your approval before it is appended to §16, or rejected.

**About this file.** The analysis author's own list was never saved. Five modules cite this file: `analysis/__init__.py`, `decisions.py`, `pillar1.py`, `pillar2.py` and `whatif.py`. The review cited that list's labels (A3, B3, C1, D2, E1, E3, F, G3). Those labels cannot be recovered. This file was rebuilt from the code during the review-fix pass, so its numbering is new.

**Affects** names the output a choice can change. Items marked **(code changed)** were fixed in this pass, and the fix is described.

## A. Pillar 1 (§7, §9)

1. **BiomedParse and the oracle are references (§3.1, §9.2, §9.3). (code changed)** BiomedParse was scored on every item: unmapped items had no score row and counted as Dice 0 and as failures. That biased the full and `clean_shared_strict` rows of Table 2, the leakage benefit and the target rankings. With Dice 0.80 on 73% of items, the full row showed Dice 58.6 and a failure rate of 26.8%. Now:
   - BiomedParse appears only in `table2_biomedparse_subset.csv` (mapped ∩ `clean_BiomedParse`, next to the other models on the same items);
   - the leakage benefit covers the ranked models only;
   - `target_rankings` ranks only the ranked models. The oracle keeps an unranked reference row.

   No plan question; recorded for traceability. Affects: Table 2, `h2_leakage_benefit.csv`, `h2_target_rankings.csv`.
2. **Table 2 conventions.**
   - The failure rate is the share of items without an `"ok"` mask (no record, no mask, or an empty mask).
   - Mask-only models get box IoU from the tight box of their greedy mask (§7).
   - The volume-weighted Dice (sensitivity, §7) is a point estimate without a CI. §7 says "every interval in pillar 1 is a … bootstrap", but it does not ask for an interval on this sensitivity row.

   Affects: Table 2.
3. **H1 rule order (§9.1).** When the leaked stratum meets "learned" and the clean stratum's CI upper bound is below 0.25, two outcomes hold at once. The code reports "reproduces training targets only"; "did not learn" is checked after it. Affects: the H1 label.
4. **H2.**
   - The within-cell weights are the full-test group6 composition of the original data. They are not re-estimated within each bootstrap resample.
   - The sensitivity "inferred shared clean subset" is `clean_MedReasoner ∧ clean_MedPLIB ∧ ¬unibiomed_dataset_exposed`, i.e. `biomedparse_split_unverified` items treated as test.

   Affects: H2 CIs and its sensitivity rows.
5. **Leakage benefit (§9.2 mechanism).** Only cells that have both leaked and clean items enter the average. Affects: `h2_leakage_benefit.csv`.
6. **Table 1 colour (§2.7, §15). (code changed)** `items.jsonl` has no restorable column, and the restoration manifest is not in the package yet. `audit_table(..., restorable=…)` now adds colour rows: restorable ∩ {`full`, `clean_shared_strict`, `clean_MedReasoner`, `clean_MedPLIB`, `clean_BiomedParse`}, under both groupings. `run_all` fills them with the union of the colour runs' items. Those are the restored items that passed the §9.4 acceptance check, so the counts can fall below §2.7's 351 / 162. Proposal: port the manifest into `benchmark/` with a `colour_restorable` column, then use it here. Affects: Table 1.
7. **Colour item sets (§9.4).** `run_all` reports the primary set (restorable ∩ `clean_shared_strict`) and the secondary set (all restorable). The per-model own-clean intersections are not produced (MedPLIB 311, BiomedParse 309 ∩ mapped, LISA 351).

## B. Pillar 2 (§6.2, §10, §14)

1. **Items without a score row (§6.2). (code changed)** `rgcal.build_table` inner-joins on Dice and drops such items with only a note. `pillar1.metric_frame` counted the same items as Dice 0, so the two pillars used different populations, and an incomplete run would silently inflate C̄. Now:
   - `analysis.data.pillar2_table` keeps every item;
   - an item without a score row gets Dice 0 and `has_score_row = False`, and is a forced abstention: never answered, but in the coverage denominator;
   - `run_all` lists all such items in `tables/missing_items.csv` and in `decisions.json` `completeness`. It adds a note for every run except BiomedParse, whose unmapped items are expected.

   Affects: C̄, every pillar-2/3 population.
2. **H3 on the key secondary (§10.9, last fallback).** The plan gives the reference (δ/10 + 0.05) but no labels. The code says "valid" if no level's exceedance frequency is above the reference, else "exceeds_reference". Affects: the H3 label in branch C.
3. **H3b arm (ii) grid (§10.9).** Both arms use one grid, started at j0 from n_cal = 299 volumes (c = 0.06 at the primary). The arms then differ only in their calibration units. An analyst who ignored clustering would start at j0 from the item count (about 700 items, c = 0.03). **(code changed: sensitivity added)** `h3b` now also runs `all_items_iid_own_start`, with `used_for_decision = False`, and `h3b_decision` reports it under `sensitivity_own_start`. The decision still uses the shared grid. Proposal: confirm the shared grid. Affects: H3b "ignoring clustering inflates violations".
4. **H3b details.**
   - The n_cal volumes are drawn with replacement from all volumes, without stratification by cell. The plan says "n_cal volumes".
   - Draw b uses `bootstrap_rng(seed, b)`.
   - At the fixed-coverage operating point, a violation is any level c of C10 whose true risk exceeds U_c (at δ/10). That is simultaneous at δ, and it is compared with the same δ + 3·SE bound. The plan defines H3b only at an α.

   Affects: H3b.
5. **Rule on other signals (§14.1).** If several H4 signals would be in branch A, the one with the largest C̄ is re-run at δ/5. The re-run uses the same R = 200 splits and seed. Affects: the framing branch.
6. **Signal quality (§10.8, §11.2).**
   - It is computed on the primary population. Forced abstentions have confidence −∞: they rank lowest in AUROC/AURC and just below the smallest finite value in the Spearman correlation.
   - **(code changed)** Paired differences were reported only against S_agree. §11.2 asks for "S_sdc and S_pace vs S_ent" too, so `signal_quality` now also reports `diff_vs_S_ent` with CIs from the same replicates. The S_agree columns are unchanged.

   Affects: `signal_quality.csv`.
7. **"What it would take" (§14.3).**
   - W1 reports both the grid level c_j and the realised coverage at that threshold.
   - W2 uses 500 draws per n; the plan does not fix this. Volumes are drawn with replacement without stratification, the grid comes from the whole population, and draw b of every n uses `bootstrap_rng(seed, b)`.
   - W3 uses common random numbers (`default_rng(seed)` at each AUROC) and `power_ltt.N_REPS` replicates. Its base rate is the volume-weighted p̂0 over all items, forced abstentions included.

   Affects: W1–W3.
8. **Run metadata. (code changed)** `decisions.json` `pre_registered_sizes` is now false whenever R, B_outer, R_inner, B, B_h3b, the W2/W3 replicates, the seed or the secondary grid differ from the plan, not only under `--quick`. The differences are listed in `size_deviations`.

## C. Pillar 3 (§11, §12)

1. **H4 labels (§11.2).** The plan has three labels. A CI entirely above 0 without a Holm rejection is reported as "positive_not_significant". Affects: H4.
2. **H4 with an unavailable comparator.** The comparator keeps its place in the Holm family with p = 1, so the family stays at m = 4. In the degenerate-case check it counts as C̄ = 0. Affects: H4.
3. **E_g when undefined (H5, H6, H6c).**
   - A split with no answered deployment item in a cell contributes nothing (§11.3).
   - A bootstrap replicate whose E* is undefined counts as E* ≤ 0, which is conservative.
   - At the fixed-coverage fallback, E_g = realised cell risk at the pooled λ_0.20 − the pooled U_0.20 (U at δ/10; see `rgcal.md` B2).

   Affects: H5, H6, H6c.
4. **H5 uncertifiable cells** are taken from `rgcal.certifiability_table` at the operating α.
5. **H6 (LOCO).**
   - E^LOCO − E^Mondrian is reported only at an LTT operating point.
   - The KS diagnostic compares finite S_agree scores, cell vs rest, at item level.
   - The CT + MRI → other-cells secondary analysis is descriptive, without CIs.
6. **H6b.**
   - Volumes are drawn without stratification; the plan fixes counts only.
   - Both arms have floor(#leaked / 2) = 105 volumes.
   - "Leaked" means not `clean_MedReasoner`, which covers U-MRG-train volumes and Lingshu source datasets.
   - Each arm's LTT certificate is computed only at an LTT operating point.

   Affects: H6b companions.
7. **H7.**
   - Each model's AUROC uses its own items with a finite `seg_pred_iou`, i.e. items where the segmenter produced a mask. A sensitivity analysis uses all items, with a missing IoU at −∞.
   - "Refuted" is checked before "supported".
   - The oracle is reported but not tested.

   Affects: H7.
8. **Unanimously wrong (§11.6).** The code requires every sampled chain to give a non-empty mask. Under rgcal's convention Dice(∅, ∅) = 1, so all-empty chains would otherwise "agree". Affects: the unanimously-wrong rate.
9. **Exploratory signals (§11.1). (code changed, partly)**
   - `S_box` was the mean pairwise IoU of the 8 sampled boxes. It now uses the 9 boxes (greedy + 8 sampled; `signals.box_dispersion`).
   - Added `S_reason_ent` = −`mean_token_entropy`. This is the entropy over all generated tokens of the greedy output, which the reasoning span dominates. It is the closest cached quantity, because no adapter stores the reasoning-span entropy separately.
   - Added `S_in_image` = 1 − the out-of-image flag of the greedy box (`box_out_of_image`, or the same test on `pred_box`).
   - **Not implemented:** the logistic combination fitted on a separate 30% of calibration volumes. Fitting it within each split would also reduce the calibration units of any certificate it fed. Proposal: drop it, or define the fit by amendment before any real cache is read.

   Affects: exploratory rows of `signal_quality.csv` and the risk–coverage curves only.
10. **§12 hierarchical fallback. (code changed: newly implemented)** `pillar3.small_cell_pool` builds the pool; `run_all` writes it to `tables/small_cell_pool.csv` and `decisions.json` `small_cell_pool`.
    - **Membership:** n_cal = floor(G_c / 2) < 3·m0(α, δ), fixed at the primary (α, δ) = (0.20, 0.10), i.e. < 33. That gives PATH + US on `clean_MedReasoner`, n_cal 32.
    - **Splits and units:** the primary splits and calibration units, restricted to the pool cells.
    - **Certificate:** the pool's own grid from its deployment half, j0 from the pool's n_cal (c = 0.52 at the primary), at α ∈ {0.20, 0.25, 0.30}.
    - **Reported:** C̄, f₊, the mean realised risk, the violation frequency and the start coverage, without CIs (descriptive). Member-cell rows are labelled "no per-cell guarantee".

    Proposal: confirm the fixed membership and the reuse of the primary units.

## D. Not produced by `run_all`

- H2 sensitivity "MedPLIB threshold 0.5 / fallback as no mask" (§9.2). It needs the alternative MedPLIB masks scored; `decisions.json` notes this.
- The colour own-clean intersections (A7) and the logistic combination (C9).
- The reproduction gate (§8.2), prompt robustness (§4.7) and the bf16-vs-8-bit agreement check (§3.1). These are run-time checks outside the analysis package.
