# Corrected U-MRG-14K test benchmark

This package re-packages the 2,480-item **test** split of U-MRG-14K (MedReasoner, AAAI-26, [arXiv 2508.08177](https://arxiv.org/abs/2508.08177); HF [`zzzyzh/U_MRG_14k`](https://huggingface.co/datasets/zzzyzh/U_MRG_14k) at revision `c09466bec193fc4600d1cfacde3e15918ba7e2a4`) with three additions:

- **Corrected box and point targets** for the 647 items whose released targets are mis-scaled.
- **Per-item contamination flags** and per-model clean subsets.
- **A six-cell modality grouping** (`group6`) for Mondrian calibration.

It also provides a scorer that replicates MedReasoner's metrics on the cached prediction format (`schema/predictions.md`).

| File | What it is |
|---|---|
| `items.jsonl` | One JSON object per test item, 2,480 lines, sorted by `row_idx`. Generated; do not edit by hand. |
| `build_log.txt` | Output of the last build: input hashes, every check with `[OK]`/`[FAIL]`, counts, exceptions. |
| `build_items.py` | Regenerates the two files above from the parquet shards and the audit's flag table. |
| `gt.py` | `load_gt_mask(item_id)` and `load_image(item_id)`, read on demand from the parquet shards. |
| `metrics.py` | Dice, box IoU and pDice, replicated from MedReasoner's `eval/` code, with file and line citations. |
| `score.py` | `python -m benchmark.score <run_dir>` writes `<run_dir>/scores.parquet`. |
| `items.py` | `load_items()`, `items_by_id()`, the `GROUP6` map and the field order. |

The audit behind all of this is in `research_notes/Reliable grounding paper checks/umrg_bug_and_contamination.md`.

## 1. What was corrected, and how

**The bug.** The masks are correct, but 647 of 2,480 items (26.1%) have wrong `bbox_2d` and `point_2d` in `reward_model.ground_truth`. For those items:

> released = correct × (1024 / W, 1024 / H), per axis

W × H is the size of the source image before U-MRG resized it to 840 × 840. The coordinates look as if they were taken in IMIS's 1024 × 1024 frame and then rescaled with 840/W instead of 840/1024. That reading of the pipeline is a hypothesis; only the arithmetic is verified.

**Where W × H comes from:**

| Rule (from the item ID) | Source W × H | Factor (sx × sy) | Test items |
|---|---|---|---|
| IMIS-Bench shape tuple `(K, H, W, 1)` in the ID, e.g. `x___ct_train_1001_325.(7, 512, 512, 1)_…`, `160.(1, 288, 384, 1)_polyp_000.png` | from the tuple | 1024/W × 1024/H | 516 (15 distinct sizes) |
| same, with W = H = 1024 | 1024 × 1024 | 1 (released targets already correct) | 68 (unchanged) |
| EndoVis `seq_<n>_frame<m>_…` | 512 × 512 | 2.0 × 2.0 | 110 |
| PH2 `IMD<nnn>_…` | 768 × 560 (PH2 native) | 1.333 × 1.829 | 20 |
| SICAPv2 tile `16B…_Block_Region_…` | 512 × 512 | 2.0 × 2.0 | 1 |
| everything else (BiomedParse-style, SA-Med2D-style `ct_00--…`) | none | none | 1,833 (unchanged) |

The IMIS sizes come straight from the ID. For the three tuple-less families, the size is the one whose exact factor matches the least-squares factor fitted to that family's boxes (EndoVis median 1.996, PH2 1.331 × 1.826, the tile 1.998 × 1.996). Across all 647 items the rule factor is within 2.42% of the per-item fitted factor (median 0.29%).

**The correction.** `gt_box = released / factor` and `gt_points = released / factor`, per axis, rounded half-up to the integer pixel grid (the release's own convention: integer coordinates, inclusive box maxima). Rounding moves a coordinate by at most 0.5 px. Worked examples, all from `build_log.txt`:

| Item | W × H | Released box → corrected | Mask tight box |
|---|---|---|---|
| `x___ct_train_1001_325.(7, 512, 512, 1)_heart_ascending_aorta_000.png` | 512 × 512 (÷2, ÷2) | `[289, 853, 674, 1265]` → `[145, 427, 337, 633]` | `[145, 427, 337, 633]` |
| `160.(1, 288, 384, 1)_polyp_000.png` (CVC-ClinicDB) | 384 × 288 (÷2.667, ÷3.556) | `[674, 525, 1214, 1549]` → `[253, 148, 455, 436]` | `[253, 148, 456, 436]` |
| `IMD389_lesion_000.png` (PH2, GitHub issue #4) | 768 × 560 (÷1.333, ÷1.829) | `[114, 216, 970, 1343]` → `[86, 118, 728, 734]` | `[86, 119, 728, 734]` |
| `seq_6_frame174_prograsp_forceps_000.png` | 512 × 512 (÷2, ÷2) | `[20, 1201, 281, 1665]` → `[10, 601, 141, 833]` | `[10, 601, 141, 833]` |

**Verification.** Every item is checked against its GT mask, and anything that fails is listed under "Exceptions" in `build_log.txt`; the build never silently changes a target. Results of the current build:

- **Mis-scaled items (647):** corrected box IoU against the mask's inclusive tight box is ≥ 0.926 (median 0.997), and every corner is within 1 px. 1,294/1,294 corrected points lie on the mask; before correction only 2 did.
- **Unchanged items (1,833):** released box IoU against the mask box is ≥ 0.915, and 3,666/3,666 points lie on the mask.
- **Exceptions:** 0 boxes and 0 points.
- **Consistency of the flag:** `mis_scaled` from the ID rule equals the mask census (any released box corner more than 2 px from the mask box) and the audit CSV flag on all 2,480 items.

**What changes in the metrics.**

- **IoU and pDice change:** MedReasoner scores them against the released targets (`eval/eval.py` L148-L151, `eval/vllm_eval.py` L139-L145). `score.py` reports both variants, `*_corrected` and `*_released`.
- **Dice does not change** for fixed predictions: it uses only the mask (`eval/statistic.py` L186-L227).
- **Retrained models would change:** the RL reward used the same mis-scaled targets for about 25% of the train split, so a model retrained on corrected targets would change, Dice included.

## 2. `items.jsonl` fields

| Field | Meaning |
|---|---|
| `item_id` | U-MRG `extra_info.id` (unique; equals the audit CSV `id`). Prediction records key on this. |
| `row_idx` | Global row in the test split (`extra_info.index`), 0–2479. |
| `parquet_file`, `parquet_row` | Shard basename and row within it (`gt.py` uses these). |
| `modality` | `extra_info.modal`: CT, MRI, X-ray, Endoscopy, Pathology, Ultrasound, Fundus, Dermoscopy, Digital Mammography, OCT. |
| `group6` | Calibration cell (§4). |
| `supercategory`, `category` | `extra_info` fields as released. |
| `source_family`, `source_dataset`, `volume_group` | From the audit's ID parser. `volume_group` (`<dataset>\|<volume, patient, video or 2-D image>`) is the unit for grouped calibration/test splits. |
| `health` | `extra_info.health` verbatim (`N` 1,299, `Y` 1,181). Upstream does not document what it means. |
| `query` | The clinical question (`extra_info.problem`). |
| `prompt_medreasoner` | `prompt[0].content` exactly as stored in the parquet. It equals `query` for all 2,480 items. MedReasoner's evaluation inserts it as `{Question}` into its fixed user-prompt template (`eval/eval.py` L40-L104), so adapters must apply that template; it is not stored here. |
| `gt_box`, `gt_points` | **Corrected** targets, `[x1, y1, x2, y2]` (inclusive maxima) and `[[x, y], [x, y]]`, integer pixels on the 840 × 840 image. |
| `gt_box_released`, `gt_points_released` | Targets as released (`reward_model.ground_truth`). |
| `mis_scaled` | True for the 647 corrected items. |
| `scale_factor` | `[1024/W, 1024/H]` for mis-scaled items (released = corrected × factor); `null` otherwise. |
| `source_wh` | `[W, H]` used by the rule; `null` for families without a size rule. It is set, with factor 1, for the 68 IMIS 1024² items. |
| `gt_box_from_mask` | Inclusive tight box of the GT mask. See §2.1 for which box the MedSAM2 oracle uses. |
| `mask_area` | GT foreground pixels. |
| `gt_box_iou_mask`, `gt_points_on_mask` | Verification results for `gt_box` and `gt_points`. |
| exposure flags | See §3. |
| clean flags | See §3. |

### 2.1 The MedSAM2 oracle box

The MedSAM2 oracle-box baseline (`inference/medsam2_oracle`) prompts with **`gt_box_from_mask`**, the GT mask's inclusive tight box, by default. It comes from the GT mask alone, so it does not depend on the released targets or on their correction. `--box-source gt_box` uses the corrected target box instead, which is the box a perfect reasoner would emit. The run records which box it used (`meta.json["decoding"]`, signal `x_box_source`). Report the default unless stated otherwise.

The two boxes differ by **at most 2 px per corner**:

- 0 px on 554 items, 1 px on 1,925 and 2 px on 1 (`endoscopy_00--kvasir_seg--cju77vvcwzcm50850lzoykuva--2d_none.png_000.png`: `[141, 538, 477, 756]` vs `[142, 540, 478, 757]`).
- The difference is systematic. Of the 9,920 coordinates, `gt_box − gt_box_from_mask` is −1 for 3,362, −2 for 1, +1 for 6 and 0 for the rest.

## 3. Leakage flags and clean subsets

The flags are copied from the audit's `umrg_test_item_flags.csv` and cross-checked item by item against `meta/clean_subsets.json` (0 disagreements).

| Flag | Items | Meaning |
|---|---|---|
| `umrg_train_same_volume` | 737 | Shares a CT/MR volume, patient or surgical video with U-MRG **train**, which is MedReasoner's training data. |
| `lingshu_source_dataset` | 296 | Comes from a dataset that Lingshu-7B (MedReasoner's base model) lists as a source: COVID-19 Radiography, BUSI, PanNuke, LiverUS. |
| `mecovqa_same_volume` | 926 | Shares a volume, patient or 2-D image with MeCoVQA training (MedPLIB). |
| `mecovqa_exact_image` | 128 | The same image or slice as a MeCoVQA training record. |
| `mecovqa_grounding_volume` | 538 | A volume that had MeCoVQA-G segmentation supervision (all CT). |
| `biomedparse_split_unverified` | 202 | BiomedParse-family item whose BiomedParse train/test split could not be checked (gated or renamed zips). The other 1,329 sit in BiomedParse's test split. |
| `unibiomed_dataset_exposed` | 260 | WORD, autoPET or KiTS: datasets in UniBiomed training whose split cannot be mapped. |

The clean-subset flags are combinations of the exposure flags (checked by the build):

- `clean_MedReasoner = not umrg_train_same_volume and not lingshu_source_dataset`
- `clean_MedPLIB = not mecovqa_same_volume`
- `clean_BiomedParse = not biomedparse_split_unverified`
- `clean_UniBiomed = clean_BiomedParse and not unibiomed_dataset_exposed`
- `clean_shared_strict = clean_MedReasoner and clean_MedPLIB and clean_BiomedParse and clean_UniBiomed`

LISA-7B has no known exposure, so all 2,480 items are clean for it. Citrus-V's training data cannot be enumerated, so it has no clean subset.

**Subset sizes**, as items / volume groups:

| Subset | Items / groups | CT | MRI | XR+MG | ENDO+DERM+FUNDUS+OCT | PATH | US | Mis-scaled |
|---|---|---|---|---|---|---|---|---|
| Full test | 2,480 / 987 | 804/268 | 681/221 | 349/174 | 347/195 | 166/40 | 133/89 | 647 |
| `clean_MedReasoner` | 1,447 / 623 | 359/139 | 517/140 | 188/94 | 237/185 | 59/20 | 87/45 | 137 |
| `clean_MedPLIB` | 1,554 / 679 | 266/129 | 400/137 | 296/141 | 312/162 | 166/40 | 114/70 | 296 |
| `clean_BiomedParse` | 2,278 / 880 | 768/253 | 630/208 | 311/154 | 270/136 | 166/40 | 133/89 | 647 |
| `clean_UniBiomed` | 2,054 / 813 | 544/186 | 630/208 | 311/154 | 270/136 | 166/40 | 133/89 | 469 |
| **`clean_shared_strict`** | **774 / 349** | 117/63 | 289/87 | 97/41 | 125/93 | 59/20 | 87/45 | 90 |

Caveats carried over from the audit:

- Cross-family exact-slice matching assumes one axis and index convention.
- Segmenter training corpora (MedSAM2, SAM-Med2D) were not audited.
- Treating the 202 unverified BiomedParse items as test would give a 940-item "inferred" shared subset; that subset is not flagged here.

## 4. `group6` (Mondrian cells)

| `group6` | Modalities | Full: items / groups | Shared clean: items / groups |
|---|---|---|---|
| `CT` | CT | 804 / 268 | 117 / 63 |
| `MRI` | MRI | 681 / 221 | 289 / 87 |
| `XR+MG` | X-ray, Digital Mammography | 349 / 174 | 97 / 41 |
| `ENDO+DERM+FUNDUS+OCT` | Endoscopy, Dermoscopy, Fundus, OCT | 347 / 195 | 125 / 93 |
| `PATH` | Pathology | 166 / 40 | 59 / 20 |
| `US` | Ultrasound | 133 / 89 | 87 / 45 |

OCT (17 items) and mammography (23) are too small to calibrate separately, which is why they are pooled. Split calibration and test by `volume_group`, not by item.

## 5. Ground truth access (`gt.py`)

```python
from benchmark.gt import load_gt_mask, load_image
m = load_gt_mask(item_id)   # np.ndarray[bool], (840, 840), read-only, cached
im = load_image(item_id)    # PIL.Image, RGB, 840 x 840 (all released images are grey, R=G=B)
```

- **Where the shards are read from:** the directory in the environment variable `UMRG_PARQUET_DIR`, read at call time. The default is the audit's scratchpad copy (see `gt.DEFAULT_PARQUET_DIR`).
- **What is cached:** all mask PNG bytes (about 4 MB), the last two image row groups, and the last 128 decoded masks. `clear_cache()` empties them.

## 6. Scoring (`score.py`)

```bash
.venv/bin/python -m benchmark.score runs/<model>/<run_id>          # writes runs/<model>/<run_id>/scores.parquet
```

- **Rows:** one per prediction record, sorted by `row_idx` then `sample_idx`.
- **Identifier and status columns:**
  - `item_id`, `sample_idx`, `model`, `run_id`;
  - `pred_area`, `gt_area`;
  - `mask_status` (`ok` / `empty` / `none`), `box_status` and `points_status` (`ok` / `missing` / `malformed`);
  - `box_inverted`: the scored box has x1 > x2 or y1 > y2 (its IoU is then 0, see below);
  - `error`, passed through from the record.
- **Metric columns:**

| Column | Definition (MedReasoner commit `920fc2cf`) |
|---|---|
| `dice` | `2·inter / (pred_area + gt_area + 1e-6)`, from `eval/utils.py` L73-L75 against `masks[0]/255` (`eval/statistic.py` L186, L195). Explicit conventions: an empty or missing prediction gives 0. Both masks empty cannot happen, because no GT mask is empty; an empty GT raises. A perfect mask of n pixels gives `2n / (2n + 1e-6)`, which is **never exactly 1.0** on the 840 × 840 frame (above 1 − 5e-7; any imperfect mask is below 1 − 7e-7). Do not test `dice == 1.0` or use τ = 1 with a strict `dice < τ`; see `metrics.dice`. |
| `iou_corrected`, `iou_released` | `eval/utils.py` L32-L40: continuous coordinates, no +1, `+1e-6` in the denominator, no coordinate-order check. Computed against `gt_box` and `gt_box_released`. The box scored is the one the model emitted: `signals.x_pred_box_raw` if the record has it, else `pred_box`. The MedReasoner adapter sorts `pred_box` for the schema and keeps the raw box there. Upstream scores the raw box, and an inverted box never intersects, so its IoU is 0 here too. A raw box that does not sort to `pred_box` raises a warning, and `pred_box` is scored. |
| `pdice_corrected`, `pdice_released` | `eval/utils.py` L42-L71, using the first two predicted points. Computed against `gt_points` and `gt_points_released`. |

**Missing and malformed outputs.**

- **Missing** (`pred_box` or `pred_points` null): the metric is NaN.
- **Malformed** (present but not numeric, or the wrong length): the metric is 0.0, as with upstream's exception handler (`eval/eval.py` L152-L155).
- **Reproducing MedReasoner's table numbers:** average with NaN counted as 0 (`medreasoner_mean`). Upstream keeps failed items in the mean as 0 (`eval/statistic.py` L81-L106).
- **Mask-only models:** the box and point columns are all NaN; do not report them.

**pDice discrepancy in the upstream code.**

- The paper defines pDice as the Dice of the two discs, `2·|A∩B| / (|A|+|B|)`.
- The code divides by the union instead: `2·|A∩B| / (|A∪B| + 1e-5)` (`eval/utils.py` L68-L70). The RL reward does the same (`verl/utils/reward_score/med_grounding.py` L305-L318).
- The reported "pDice" is therefore 2 × disc IoU. It ranges over [0, 2], and a perfect point pair scores about 2.0.
- `score.py` replicates the code so numbers stay comparable with the paper. `metrics.disc_dice_from_pdice(p) = 2p / (2 + p)` converts to the paper's definition. The conversion is monotone, so rankings are unchanged.

**Other deviations from upstream:**

- **Rounding:** per-item values are not rounded to 4 decimals (upstream rounds them; the effect on a mean is < 5e-5).
- **Near-tangent circles:** the `acos` arguments in pDice are clipped to [-1, 1]. Upstream raises there and records IoU = pDice = 0.
- **Coupled failures:** upstream zeroes IoU when pDice raises, and vice versa; here they are independent.

**Validation.** `score.py` checks the run before scoring:

- **Errors** (`ValueError`): unknown `item_id`s, duplicate `(item_id, sample_idx)` pairs, and masks that are not single-channel 840 × 840 PNGs with values {0, 255}.
- **Missing mask files:** these raise `FileNotFoundError`.
- **Warnings:** a record whose `mask_empty` disagrees with its PNG, or whose `signals.x_pred_box_raw` does not sort to its `pred_box`.

## 7. Licence note

- **Upstream licences:** the U-MRG-14K card carries no licence. Its content derives from SA-Med2D-20M and BiomedParseData, both CC BY-NC-SA 4.0, and from IMed-361M / IMIS-Bench (Apache-2.0 on its card).
- **What this package redistributes:** only item IDs, the released query strings and target coordinates (needed to reproduce the original metrics), and annotations derived from them (corrected targets, flags, groups).
- **What it does not redistribute:** images or masks. Users fetch those from the original dataset.
- **Terms:** treat the derived files as CC BY-NC-SA 4.0 (non-commercial, share-alike, attribute U-MRG-14K / MedReasoner and the underlying source datasets).

## 8. Regenerating

```bash
cd /Users/yamanalrifai/reliable-grounding

# 1. Test shards (380 MB). Check them against the sha256 values in build_log.txt.
#    data/test-00000-of-00002.parquet  a57d5dda129bfa9cf885347bb5866f9016011c52777df1e488c4b9bf3b8328cf
#    data/test-00001-of-00002.parquet  e7591a9d44e4a3e0b1a91627b1271d0ee7709610a6c43cb92be6597df969635a
#    from https://huggingface.co/datasets/zzzyzh/U_MRG_14k (revision c09466bec193fc4600d1cfacde3e15918ba7e2a4)
export UMRG_PARQUET_DIR=/path/to/dir/with/the/two/shards

# 2. Build items.jsonl and build_log.txt (about 10 s). Exits 1 if any check fails.
.venv/bin/python -I -m benchmark.build_items \
    --flags-csv "/Users/yamanalrifai/research_notes/Reliable grounding paper checks/umrg_test_item_flags.csv" \
    --meta-dir  /private/tmp/claude-501/-Users-yamanalrifai/45c5415f-bd3f-4df1-86cd-1f5f57bff0c3/scratchpad/plancheck/umrg-audit/meta

# 3. Tests. The rebuild test checks that items.jsonl is reproduced byte for byte.
.venv/bin/python -m pytest tests/test_benchmark.py
```

The build is deterministic: the same inputs give the same `items.jsonl` (its sha256 is in the log) and the same log.

`--meta-dir` is optional. It names a directory holding the audit's `clean_subsets.json`, used only for an extra cross-check of the flags.

- **Default:** the first of these that holds the file: the flags CSV's directory (`research_notes/Reliable grounding paper checks/`), then the audit scratchpad's `meta/`. The scratchpad is temporary, so copying `clean_subsets.json` (0.9 MB) next to the flags CSV keeps the cross-check available.
- **Without it:** `items.jsonl` is identical. The log says `meta dir: not used` and lacks the two `clean_subsets.json` check lines. The rebuild test checks both cases: with the file it compares the log byte for byte; without it, it compares everything but those three lines.
- **Parquet:** the default `UMRG_PARQUET_DIR` is also a scratchpad copy. If the shards are missing, the six parquet-backed tests are skipped and pytest prints a warning saying that `items.jsonl` was not checked against the data.

## 9. Reconciliation with the audit notes

All headline numbers match:

- 2,480 items and 647 mis-scaled.
- 737, 926 and 128 for the U-MRG-train, MeCoVQA same-volume and MeCoVQA exact-image flags.
- 774 / 349 shared strict clean, with 90 mis-scaled items inside it.
- The per-cell counts in §3 and §4.

Two small differences, both explained in `build_log.txt`:

- **Corrected points on the mask:** the audit reported 1,293/1,294 and this build has 1,294/1,294. The audit divided by the per-item *fitted* factor; for the SICAPv2 tile, 1678 / 1.9976 = 840.0 falls just outside the 840-px frame. The exact factor 2.0 gives 839, which is on the mask.
- **Released points on the mask among mis-scaled items:** the audit summary says 1; its own census data and this build both give 2 (`16B0022615_…` and `x___DATA_052_198.(1, 682, 865, 1)_breast_tumor_000.png`, one point each, by coincidence).
