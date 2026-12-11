# U-MRG-14K corrections: corrected box/point targets, leakage flags and clean subsets

This package makes the audit of the U-MRG-14K **test** split (MedReasoner, AAAI-26, [arXiv 2508.08177](https://arxiv.org/abs/2508.08177)) reusable. It applies to the Hugging Face dataset [`zzzyzh/U_MRG_14k`](https://huggingface.co/datasets/zzzyzh/U_MRG_14k) at revision **`c09466bec193fc4600d1cfacde3e15918ba7e2a4`**, which was still the current revision on 2026-11-26. It contains:

- **Corrected targets.** Box and point targets for the 647 of 2,480 test items whose released `bbox_2d` / `point_2d` are mis-scaled, each checked against its GT mask.
- **Leakage flags and clean subsets.** Per-item train/test and pre-training exposure flags, and per-model clean subsets.
- **A train-split script.** It applies the same correction to your own copy of the train split (3,135 of 12,309 rows).

The package holds item IDs, coordinates and derived flags only. It contains **no question text, no images and no masks** (§9).

> Status: released with the paper's code repository under CC BY-NC-SA 4.0 (§9, §11).

| File | What it is |
|---|---|
| `corrected_targets.csv` | 2,480 rows, one per test item. Released and corrected box and points, the rule and factor applied, and the check against the GT mask. |
| `leakage_and_subsets.csv` | 2,480 rows, same order. Exposure flags and membership of every clean subset, under rule V (the paper's analyses) and under the audit grouping. |
| `correct_train_targets.py` | Standalone script (Python ≥ 3.9 + pyarrow). It applies the rule to the rows of your local copy of any split and writes corrected targets. Optionally it also checks them against the masks and writes corrected parquet copies. |
| `build.py` | Regenerates the two CSVs, `build_log.txt` and `SHA256SUMS` from `benchmark/items.jsonl`, the rule-V overlay and the parquet shards, and checks every count. |
| `build_log.txt` | Output of the last build: input hashes, 109 `[OK]` checks, 0 failures. |
| `test_release.py` | Checks the CSVs: row counts, the rule, mask checks, subset definitions and sizes, no question text. Uses the standard library only. |
| `SHA256SUMS` | sha256 of the files above (`shasum -a 256 -c SHA256SUMS`). |

---

## 1. What is corrected, and why

**The bug.** U-MRG-14K stores every image and mask at 840 × 840. For items whose source image was not 1024 × 1024, the released targets in `reward_model.ground_truth` are:

> **released = correct × (1024 / W, 1024 / H)**, per axis,

where W × H is the size of the source image. The masks are correct; only `bbox_2d` and `point_2d` are affected. The coordinates look as if they were taken in IMIS-Bench's 1024 × 1024 frame and then rescaled with 840/W instead of 840/1024. That reading of the pipeline is a hypothesis; only the arithmetic is verified.

**W × H comes from the item ID** (`extra_info.id`). The rule is `source_size()` in `benchmark/build_items.py` and in `correct_train_targets.py`; the first match wins.

| `rule` code | ID pattern | W × H | Factor sx × sy | Test items |
|---|---|---|---|---|
| `imis_shape_tuple` | IMIS-Bench shape tuple `.(K, H, W, 1)`, e.g. `x___ct_train_1001_325.(7, 512, 512, 1)_…`, `160.(1, 288, 384, 1)_polyp_000.png` | from the tuple (15 sizes) | 1024/W × 1024/H | 516 |
| `imis_shape_tuple_1024` | same, with W = H = 1024 | 1024 × 1024 | 1, unchanged | 68 |
| `endovis_seq` | `seq_<n>_frame<m>_…` | 512 × 512 | 2 × 2 | 110 |
| `ph2_imd` | `IMD<nnn>_…` | 768 × 560 (PH2 native) | 1.333 × 1.829 | 20 |
| `sicapv2_tile` | `<nn>B<digits>[letter]_Block_Region_…` | 512 × 512 | 2 × 2 | 1 |
| `none` | everything else (BiomedParse- and SA-Med2D-style IDs) | — | 1, unchanged | 1,765 |

- **IMIS sizes** are read straight from the ID.
- **The three tuple-less families:** the size is the one whose exact factor matches the least-squares factor fitted to that family's boxes (EndoVis median 1.996; PH2 1.331 × 1.826; the tile 1.998 × 1.996).
- **Fit:** across all 647 items the rule factor is within 2.42% of the per-item fitted factor (median 0.29%; `benchmark/build_log.txt`).
- **The optional letter in the SICAPv2 pattern** occurs only in train (`18B0002930B_…`, 4 of the 8 train tiles). `benchmark/build_items.py`, which builds the test split only, does not accept it; on all 2,480 test IDs the two patterns agree.

**The correction.** `corrected = round_half_up(released / s)` per coordinate, with `s = sx` for x and `sy` for y. The result lies on the integer pixel grid of the 840 × 840 image, the release's own convention (inclusive box maxima). Rounding moves a coordinate by at most 0.5 px. Items with factor 1 keep their released targets unchanged.

Worked examples (from `build_log.txt` and the CSV):

| Item | W × H | Released box → corrected | Mask tight box | Released points → corrected |
|---|---|---|---|---|
| `x___ct_train_1001_325.(7, 512, 512, 1)_heart_ascending_aorta_000.png` | 512 × 512 | `[289, 853, 674, 1265]` → `[145, 427, 337, 633]` | `[145, 427, 337, 633]` | `[[482, 1057], [481, 1198]]` → `[[241, 529], [241, 599]]` |
| `160.(1, 288, 384, 1)_polyp_000.png` (CVC-ClinicDB) | 384 × 288 | `[674, 525, 1214, 1549]` → `[253, 148, 455, 436]` | `[253, 148, 456, 436]` | `[[938, 1070], [1019, 808]]` → `[[352, 301], [382, 227]]` |
| `IMD389_lesion_000.png` (PH2; [issue #4](https://github.com/PRIS-CV/MedReasoner/issues/4)) | 768 × 560 | `[114, 216, 970, 1343]` → `[86, 118, 728, 734]` | `[86, 119, 728, 734]` | `[[527, 773], [317, 1038]]` → `[[395, 423], [238, 568]]` |
| `seq_6_frame174_prograsp_forceps_000.png` (EndoVis) | 512 × 512 | `[20, 1201, 281, 1665]` → `[10, 601, 141, 833]` | `[10, 601, 141, 833]` | `[[162, 1575], [135, 1442]]` → `[[81, 788], [68, 721]]` |

**Why it matters.** The evaluation code is cited at [PRIS-CV/MedReasoner](https://github.com/PRIS-CV/MedReasoner) commit `920fc2cf`, still the head of `main` on 2026-11-26.

- **IoU and pDice** are scored against the released targets: `eval/eval.py` L148-L151, and `eval/vllm_eval.py` L139-L145 for the API/vLLM baselines. On the 647 items those numbers compare predictions with wrong targets.
- **Dice is unaffected** for any fixed set of predictions. It uses only `masks[0]`, and the masks are correct (`eval/statistic.py` L180-L227).
- **The RL reward** uses `reward_model.ground_truth` (box and points) and never the mask (`verl/workers/reward_manager/med_reasoner.py` ~L75-L84). It therefore used the mis-scaled targets on about a quarter of the train split (3,135/12,309 by the ID rule). A model retrained on corrected targets could change on every metric, Dice included.

## 2. How it was verified

Every test item is checked against its own GT mask (`masks[0]`, binary {0, 255}, foreground > 127). The box is compared with the mask's inclusive tight box; each point is checked for lying on a foreground pixel.

- **Mis-scaled items (647).**
  - Corrected box IoU with the mask box is ≥ 0.9 for 647/647 (min 0.926, median 0.997), and every corner is within 1 px (mean 0.53 px).
  - The released boxes have IoU ≤ 0.334, and 0 for 562 of them.
  - 1,294/1,294 corrected points lie on the mask; before correction, 2 did.
- **Unchanged items (1,833).** Released box IoU ≥ 0.915 (median 0.990), and 3,666/3,666 points on the mask.
- **Every item** passes (box IoU ≥ 0.9 or every corner within 2 px, and both points on the mask): 2,480/2,480. Exceptions: 0.
- **The ID rule equals the mask census.** The rule flags exactly the items whose released box has a corner more than 2 px from the mask box: 0 disagreements in either direction. 573 of the 647 have a released coordinate above 840; 74 are wrong but stay inside the image.

`build.py` re-derives everything rather than copying it:

- **Released targets** are re-read from the parquet's `reward_model.ground_truth` and compared with `items.jsonl`.
- **The rule** is re-applied from the IDs, and every corrected target is re-checked against its mask, read through `benchmark.gt`.
- **The train script** `correct_train_targets.py` gives the same rule, factor and corrected targets on all 2,480 test items. Run on the test shards (`--split test --verify-masks`), it writes a CSV identical to `corrected_targets.csv` on all 38 shared columns. Its `--write-parquet` copies differ from the originals only in `reward_model.ground_truth` of the 647 rows; schema and HF metadata are preserved.
- **Every count** is compared with `benchmark/build_log.txt`, `paper_facts.json` (the paper's facts file; recorded in `build_log.txt` under its original path `paper_facts.json`) and `docs/power/outputs/cell_counts.csv`. Input hashes are compared with the pre-registration manifest `docs/power/outputs/prereg_sha256.txt`.
- **Train-split counts** come from the audit's metadata dump of the train split (IDs and released targets only).

`test_release.py` then checks the two CSVs on their own (§7).

## 3. Exact counts and where each comes from

"build_log" means `benchmark/build_log.txt`; "facts" means `paper_facts.json` (key given). Every row is re-checked by `build.py`, and the matching `[OK]` line is in this package's `build_log.txt`.

| Quantity | Value | Source |
|---|---|---|
| Test items | 2,480 | build_log `[OK] test rows: 2480`; facts `data.n_test_items` |
| Mis-scaled test items | **647 / 2,480 (26.1%)** | build_log `[OK] mis_scaled by the ID rule: 647`; facts `audit.mis_scaled.n`, `audit.mis_scaled.pct` |
| … by family | IMIS 516/584, EndoVis 110/110, PH2 20/20, SICAPv2 tile 1/1, BiomedParse 0/1,531, SA-Med2D 0/234 | build_log `== Mis-scaled by source family`; facts `audit.mis_scaled.by_source.IMIS` |
| … with a released coordinate > 840 | 573 (74 in bounds) | facts `audit.mis_scaled.out_of_bounds` |
| … in volume groups | 168 (rule V) / 187 (audit) | facts `subset.mis_scaled.ruleV` / `.package` |
| Corrected box IoU vs mask box, mis-scaled | ≥ 0.9 for 647/647; min 0.926, median 0.997; corners ≤ 1 px | build_log `== Verification…`; facts `audit.mis_scaled.corrected_box_iou_min` |
| Corrected points on the mask, mis-scaled | 1,294/1,294 (released: 2) | build_log; facts `audit.mis_scaled.points_on_mask_corrected` |
| Train rows mis-scaled by the ID rule | **3,135 / 12,309 (25.5%)** | facts `audit.mis_scaled.train_rule`, `data.n_train_items` |
| … with a released coordinate > 840 | 2,768; every one is flagged by the rule, and 0 corrected targets leave the frame | audit notes §0, §1.2 (`research_notes/…/umrg_bug_and_contamination.md`) |
| U-MRG-train same volume/patient/video (rule V) | **759 / 2,480 (30.6%)**, 239 groups | facts `audit.flag.umrg_train_same_volume.ruleV`, `audit.leak.umrg_train.pct_ruleV` |
| … audit grouping | 737 (29.7%), 236 groups | build_log `== Exposure flag counts`; facts `…package` |
| MeCoVQA same volume (rule V / audit) | 931 / 926 | facts `audit.flag.mecovqa_same_volume.*`; build_log |
| MeCoVQA exact image; MeCoVQA-G grounding volume | 128; 538 | facts `audit.flag.mecovqa_exact_image.*`, `…grounding_volume.*`; build_log |
| Lingshu source dataset | 296 | facts `audit.flag.lingshu_source_dataset.*`; build_log |
| UniBiomed dataset exposed; BiomedParse split unverified | 260; 202 | facts `audit.flag.unibiomed_dataset_exposed.*`, `…biomedparse_split_unverified.*`; build_log |
| Mis-scaled items outside `clean_MedReasoner` (rule V) | 530 / 647 (81.9%) | facts `audit.leak.mis_scaled_and_leaked` |
| **`clean_MedReasoner`, rule V** | **1,425 items / 601 volume groups** | facts `subset.clean_MedReasoner.ruleV`; `cell_counts.csv` |
| `clean_MedReasoner`, audit grouping | 1,447 / 623 | build_log; facts `subset.clean_MedReasoner.package` |
| **`clean_shared_strict`, audit grouping** | **774 / 349** (90 mis-scaled inside) | build_log `[OK] shared strict clean: 774 items / 349 volume groups`; facts `subset.clean_shared_strict.package` |
| `clean_shared_strict`, rule V | 769 / 344 (85 mis-scaled inside) | facts `subset.clean_shared_strict.ruleV`; `cell_counts.csv` (the 85 is computed here) |
| Other subsets, rule V / audit | see §4 | facts `subset.*`; build_log; `cell_counts.csv` |
| Volume groups, full test | 968 (rule V) / 987 (audit) | facts `data.n_groups_ruleV` / `data.n_groups_package` |

**Note on 774 vs 769.** The audit grouping treats every 2-D colonoscopy frame as its own group, and 774 is the shared strict subset under that grouping. Rule V groups consecutive CVC-ClinicDB frames by video. That removes 5 CVC-ClinicDB frames from the shared strict subset, giving 769. Every analysis in the paper uses rule V. The CSV carries both columns: `clean_shared_strict` (rule V) and `clean_shared_strict_audit`.

## 4. Leakage flags and clean subsets

The flags come from the audit's per-item table. They are carried by `benchmark/items.jsonl` (audit grouping); the rule-V overlay `docs/power/outputs/video_source_overrides.csv` is then applied through `benchmark.items.load_analysis_items()`. They are matched from the item IDs: source dataset and volume, patient, video or 2-D image.

| Column | Items, rule V (audit) | Meaning |
|---|---|---|
| `umrg_train_same_volume` | 759 (737) | Shares a CT/MR volume, patient or video with U-MRG **train**, MedReasoner's training data. |
| `mecovqa_same_volume` | 931 (926) | Shares a volume, patient or 2-D image with MeCoVQA training (MedPLIB). |
| `mecovqa_exact_image` | 128 | Same image or slice as a MeCoVQA training record. |
| `mecovqa_grounding_volume` | 538 | A volume that had MeCoVQA-G segmentation supervision (all CT). |
| `lingshu_source_dataset` | 296 | From a dataset that Lingshu-7B (MedReasoner's base model) lists as a source: COVID-19 Radiography, BUSI, PanNuke, LiverUS. |
| `unibiomed_dataset_exposed` | 260 | WORD, autoPET or KiTS: datasets in UniBiomed training whose split cannot be mapped. |
| `biomedparse_split_unverified` | 202 | BiomedParse-family item whose BiomedParse train/test split could not be checked. The other 1,329 BiomedParse-family items are in BiomedParse's test split. |

**Rule V** (`docs/analysis_plan.md` §2.3, 27 override rows).

- **CVC-ClinicDB:** the 20 test frames are 1–8 frames from a U-MRG-train frame of the same videos, which the release does not identify. They form one group `CVC-ClinicDB|all`, flagged as U-MRG-train and MeCoVQA exposed.
- **PolypGen:** the 7 items with a video key in the ID are grouped by video; 2 of them become U-MRG-train exposed.
- **Kvasir-SEG, NeoPolyp and keyless PolypGen:** image-level groups are kept, and the `*_novideo` subsets drop these three sources.
- **Columns:** `rule_v_override` gives the reason for the 27 overridden rows. `volume_group_audit`, `umrg_train_same_volume_audit` and `mecovqa_same_volume_audit` keep the audit values. Rule V changes no other flag.

**Clean subsets.** Each is a function of the flags; `test_release.py` checks every row.

- `clean_MedReasoner = not umrg_train_same_volume and not lingshu_source_dataset`
- `clean_MedPLIB = not mecovqa_same_volume`
- `clean_BiomedParse = not biomedparse_split_unverified`
- `clean_UniBiomed = clean_BiomedParse and not unibiomed_dataset_exposed`
- `clean_shared_strict = clean_MedReasoner and clean_MedPLIB and clean_UniBiomed` (clean for MedReasoner, MedPLIB, BiomedParse and UniBiomed at once)
- `MedReasoner_trainvol_removed = not umrg_train_same_volume`
- `*_novideo` = the subset without Kvasir-SEG, NeoPolyp and PolypGen

LISA-7B has no known exposure, so all 2,480 items are clean for it. Citrus-V's training data cannot be enumerated, so it has no clean subset.

| Subset | Rule V: items / groups | Audit grouping: items / groups |
|---|---|---|
| full test | 2,480 / 968 | 2,480 / 987 |
| `MedReasoner_trainvol_removed` | 1,721 / 729 | 1,743 / 751 |
| **`clean_MedReasoner`** | **1,425 / 601** | 1,447 / 623 |
| `clean_MedPLIB` | 1,549 / 674 | 1,554 / 679 |
| `clean_BiomedParse` | 2,278 / 861 | 2,278 / 880 |
| `clean_UniBiomed` | 2,054 / 794 | 2,054 / 813 |
| **`clean_shared_strict`** | 769 / 344 | **774 / 349** |
| `clean_MedReasoner_novideo` | 1,362 / 544 | 1,382 / 564 |
| `clean_shared_strict_novideo` | 746 / 322 | 751 / 327 |

- **Same membership under both groupings:** `clean_BiomedParse` and `clean_UniBiomed` (only their group counts differ).
- **Not tabulated elsewhere:** the rule-V group count of `clean_UniBiomed` (794) is computed here.
- **Per group6 cell:** the rule-V counts per cell equal `docs/power/outputs/cell_counts.csv`.
  - `clean_MedReasoner`: CT 359/139, MRI 517/140, XR+MG 188/94, ENDO+DERM+FUNDUS+OCT 215/163, PATH 59/20, US 87/45.
  - `clean_shared_strict`: 117/63, 289/87, 97/41, 120/88, 59/20, 87/45.
- **Splitting:** split calibration and test data by `volume_group`, not by item.

## 5. Columns

**`corrected_targets.csv`** (43 columns; booleans are 0/1; coordinates are integer pixels on the 840 × 840 image)

| Column(s) | Meaning |
|---|---|
| `item_id` | `extra_info.id` (unique on the test split). IDs contain commas and spaces, so the CSV quotes them. |
| `row_idx` | `extra_info.index`, the global test row, 0–2479. |
| `parquet_file`, `parquet_row` | Shard and row within it at the pinned revision. |
| `modality`, `group6` | `extra_info.modal`, and the six-cell calibration grouping. |
| `source_family`, `source_dataset` | From the audit's ID parser. |
| `volume_group` | Volume/patient/video group **after rule V**. |
| `mis_scaled` | 1 for the 647 corrected items. |
| `rule`, `source_w`, `source_h` | The rule applied (§1) and the W × H it used. W and H are empty for `none`; 1024 for `imis_shape_tuple_1024`. |
| `sx`, `sy` | `1024/W`, `1024/H` as exact Python floats for mis-scaled rows, so that released ≈ corrected × factor; `1.0` otherwise. |
| `released_x1 … released_y2`, `released_p1_x … released_p2_y` | `bbox_2d` `[x1, y1, x2, y2]` (inclusive maxima) and `point_2d` `[[x, y], [x, y]]` as released. |
| `corrected_*` | The same, corrected. These equal the released values when `mis_scaled = 0`. |
| `released_out_of_bounds` | 1 if any released coordinate is > 840. |
| `mask_x1 … mask_y2` | Inclusive tight box of the GT mask. |
| `released_box_iou_mask`, `corrected_box_iou_mask` | Box IoU with the mask box, using MedReasoner's `compute_iou` formula. |
| `corrected_corner_err_px` | Largest absolute difference between a corrected box corner and the mask box. |
| `released_points_on_mask` | 0, 1 or 2 released points on the mask. |
| `corrected_p1_on_mask`, `corrected_p2_on_mask` | Each corrected point on the mask. |
| `mask_check_pass` | 1 if the corrected box has IoU ≥ 0.9 or every corner within 2 px, and both corrected points lie on the mask (2,480/2,480). |

**`leakage_and_subsets.csv`** (30 columns)

| Column(s) | Meaning |
|---|---|
| `item_id`, `row_idx`, `modality`, `group6`, `source_family`, `source_dataset`, `mis_scaled` | As above. |
| `volume_group`, `volume_group_audit` | Group under rule V and under the audit grouping. |
| `rule_v_override` | Reason for the 27 rule-V rows; empty otherwise. |
| the seven flags of §4 | Rule V. |
| `umrg_train_same_volume_audit`, `mecovqa_same_volume_audit` | The two flags rule V changes, with their audit values. |
| `MedReasoner_trainvol_removed`, `clean_MedReasoner`, `clean_MedPLIB`, `clean_BiomedParse`, `clean_UniBiomed`, `clean_shared_strict`, `clean_MedReasoner_novideo`, `clean_shared_strict_novideo` | Subset membership, rule V. |
| `clean_MedReasoner_audit`, `clean_MedPLIB_audit`, `clean_shared_strict_audit` | Subset membership under the audit grouping (the subsets rule V changes). |

## 6. Using it with the HF dataset

Download the pinned revision: `hf download zzzyzh/U_MRG_14k --repo-type dataset --revision c09466bec193fc4600d1cfacde3e15918ba7e2a4 --local-dir U_MRG_14k`, or `load_dataset("zzzyzh/U_MRG_14k", revision="c09466bec193fc4600d1cfacde3e15918ba7e2a4")`. The test shards' sha256 are in `build_log.txt` and in `correct_train_targets.py`. Join on `extra_info.id` (= `item_id`) or on `extra_info.index` (= `row_idx`).

**Score against the corrected targets** (test split):

```python
import csv, json

def corrected_targets(path="corrected_targets.csv"):
    """item_id -> {"bbox_2d": [...], "point_2d": [[..], [..]]}, the layout of reward_model.ground_truth."""
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["item_id"]: {"bbox_2d": [int(r[f"corrected_{k}"]) for k in ("x1", "y1", "x2", "y2")],
                               "point_2d": [[int(r["corrected_p1_x"]), int(r["corrected_p1_y"])],
                                            [int(r["corrected_p2_x"]), int(r["corrected_p2_y"])]]}
                for r in csv.DictReader(fh)}

corrected = corrected_targets()
# In MedReasoner's eval/eval.py (L148) and eval/vllm_eval.py, replace
#     solution = json.loads(item['reward_model']['ground_truth'])
# with
#     solution = corrected[item['extra_info']['id']]
```

Before scoring, check that your copy matches the table: `json.loads(ex["reward_model"]["ground_truth"])` should equal the `released_*` columns for every row. Alternatively, write corrected copies of the test shards with `python3 correct_train_targets.py --parquet-dir U_MRG_14k/data --split test --out test_targets.csv --write-parquet U_MRG_14k_corrected/data`; existing scoring code then runs unchanged. On the test split this gives exactly the targets in `corrected_targets.csv`.

**Select a clean subset:**

```python
import csv
with open("leakage_and_subsets.csv", newline="", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
clean_mr = {r["item_id"] for r in rows if r["clean_MedReasoner"] == "1"}             # 1,425 items, rule V
shared   = {r["item_id"] for r in rows if r["clean_shared_strict_audit"] == "1"}     # 774 items, audit grouping
```

**Train split.** This package distributes no train data. `correct_train_targets.py` reads your own downloaded copy.

```bash
hf download zzzyzh/U_MRG_14k --repo-type dataset --revision c09466bec193fc4600d1cfacde3e15918ba7e2a4 \
    --include "data/train-*" --local-dir U_MRG_14k            # 8 shards, 3.6 GB
python3 correct_train_targets.py --parquet-dir U_MRG_14k/data --out corrected_train_targets.csv
# optional: check every corrected target against its mask, and write corrected shards for retraining
python3 correct_train_targets.py --parquet-dir U_MRG_14k/data --out corrected_train_targets.csv \
    --verify-masks --write-parquet U_MRG_14k_corrected/data
```

- **Expected result:** 12,309 rows, 3,135 mis-scaled.
- **What it checks:**
  - the shard hashes against the pinned revision;
  - that every row with a coordinate above 840 is explained by the rule;
  - that every corrected coordinate lies on the 840 × 840 grid;
  - with `--verify-masks`, the same mask checks as §2, plus agreement between the ID rule and the mask census.
- **Apply it once, to the released targets.** It refuses to run on a copy that already looks corrected.
- **The CSV** holds IDs and coordinates only. The corrected parquet copies contain the dataset's images, masks and questions: keep them local and do not redistribute them.

## 7. Regenerating and testing

```bash
cd /path/to/reliable-grounding
export UMRG_PARQUET_DIR=/path/to/folder/with/test-0000{0,1}-of-00002.parquet   # default: data/umrg14k/parquet
.venv/bin/python -I release/umrg14k-corrections/build.py        # about 10 s; exit 1 if any check fails
.venv/bin/python -I release/umrg14k-corrections/test_release.py # or: python -m pytest release/umrg14k-corrections/test_release.py
.venv/bin/python -I release/umrg14k-corrections/build.py --sums-only   # after editing README.md
```

- **Determinism:** the build gives the same output files byte for byte (no timestamps). It writes the CSVs and `SHA256SUMS` only when every check passes.
- **Without the project:** `test_release.py` needs only the files of this folder and the Python standard library. When the project's `benchmark/items.jsonl` is present, it also scans both CSVs for every question string.

## 8. Limitations

- **Train split: IDs and bounds only.** The rule is verified against masks on the 2,480 test items only. On train, the evidence is the IDs and the coordinates: every one of the 2,768 rows with a released coordinate above 840 is flagged, and 0 corrected coordinates leave the frame. The train masks have not been checked. `--verify-masks` does this on your copy.
- **Inferred source sizes.** For the three families without a size in the ID (EndoVis, PH2, SICAPv2), W × H is inferred from the fitted factors. The 4 train-only SICAPv2 tiles with a letter suffix are assumed to follow the 512 × 512 rule. They are out of bounds before correction and inside the frame after it, but no mask was checked.
- **Release convention, not mask boxes.** The corrected targets follow the release's convention and are not replaced by mask boxes. They differ from the mask tight box by up to 1 px per corner on mis-scaled items and up to 2 px on unchanged items (`benchmark/README.md` §2.1).
- **ID-based leakage flags.**
  - Cross-family exact-slice matching assumes one axis and slice-index convention.
  - 202 BiomedParse-family items could not be checked against BiomedParse's split (gated or renamed archives).
  - Lingshu exposure is at dataset level, and which subset Lingshu used is unknown.
  - Segmenter training corpora (MedSAM2, SAM-Med2D) were not audited.
  - Citrus-V has no clean subset.
- **Rule V is conservative.** It treats all CVC-ClinicDB test frames as one group. Kvasir-SEG, NeoPolyp and keyless PolypGen keep image-level groups; the `*_novideo` subsets drop them.
- **Out of scope.**
  - The U-MRG-6K split is not covered.
  - The greyscale images (all 2,480 test images have R = G = B, including 496 colour-modality items) are not addressed.
  - Other dataset revisions are not covered.

## 9. Licence and what is (not) included

- **Upstream:** the U-MRG-14K dataset card states no licence. Its content derives from SA-Med2D-20M and BiomedParseData, both CC BY-NC-SA 4.0, and from IMed-361M / IMIS-Bench (Apache-2.0 on its card).
- **Included:** item IDs, the released target coordinates (needed to show and check the correction), corrected coordinates, the mask tight-box coordinates and IoU/point checks, and derived flags and groupings.
- **Excluded by default:** the question text (`extra_info.problem`, `prompt`), answers, images and masks.
- **Terms:** the derived annotations are released under **CC BY-NC-SA 4.0** (non-commercial, share-alike; see `LICENSE`), with attribution to U-MRG-14K / MedReasoner and the underlying source datasets. If the MedReasoner authors release corrected targets or set different terms for U-MRG-14K-derived annotations, this package will point to theirs and follow them.

## 10. How to cite

```bibtex
@misc{umrg14k_corrections,
  title  = {{U-MRG-14K corrections: corrected box/point targets, leakage flags and clean subsets}},
  author = {[Your name] and others},
  year   = {2026},
  note   = {[placeholder: paper / DOI / URL once published]}
}
```

Please also cite the dataset:

```bibtex
@inproceedings{yan2026medreasoner,
  title     = {{MedReasoner: Reinforcement Learning Drives Reasoning Grounding from Clinical Thought to Pixel-Level Precision}},
  author    = {Zhonghao Yan and Muxi Diao and Yuxuan Yang and others},
  booktitle = {AAAI},
  volume    = {40},
  pages     = {11577--11585},
  year      = {2026},
  doi       = {10.1609/aaai.v40i14.38141}
}
```

Cite the source datasets of the items you use as well (SA-Med2D-20M, BiomedParseData, IMed-361M / IMIS-Bench and the original datasets).

## 11. Decisions

1. **Licence:** CC BY-NC-SA 4.0 (§9).
2. **Publication:** released with the paper's code repository. One mis-scaled box had been reported upstream in MedReasoner GitHub issue #4; if the authors publish corrected targets, use theirs.
3. **Question text:** not included. `benchmark/items.jsonl` in the repository ships without it; `python -m benchmark.restore_questions` rebuilds it from the public U-MRG-14K files.
4. **Shared strict subset:** the paper uses rule V, 769 items / 344 groups; the audit-grouping count (774 / 349) is also in the CSV.
5. **Hosting:** this repository (`release/umrg14k-corrections/`).
