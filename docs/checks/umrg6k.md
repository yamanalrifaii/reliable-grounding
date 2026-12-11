# U-MRG-6K: what it is and whether it adds data

Checked 4 November 2026.
- **Dataset:** [zzzyzh/U_MRG_6k](https://huggingface.co/datasets/zzzyzh/U_MRG_6k) at revision `d131579b7770fc182f3af892b451fb3fe6cf75d3` (last modified 2025-07-31). It is ungated. The card holds only the feature schema: no description, no licence and no statement of which rows are OOD.
- **Compared against:** U-MRG-14K at `c09466be` (metadata for all 2,480 test and 12,309 train rows, the raw test parquet, and `umrg_test_item_flags.csv` from the 3 Nov audit).
- **Paper:** [arXiv 2508.08177](https://arxiv.org/html/2508.08177), App. D.3 and Table 6.
- **Code:** PRIS-CV/MedReasoner at `920fc2cf`.

The per-item table is [`umrg6k_items.csv`](umrg6k_items.csv), described in §9.

---

## 0. Verdict

| Question | Answer |
|---|---|
| What is U-MRG-6K? | **A filter of U-MRG-14K by super-category, with no new data.** Train holds 6,646 rows, which are *all* 14K-train rows in {abdomen anatomies, neoplasm, non-neoplasm, lung, brain anatomies}. Test holds 1,297 rows, which are *all* 14K-test rows in the same five. For all 7,943 rows the ID, prompt and GT box/points equal the 14K row. All 1,297 test masks are byte-identical to 14K. **0 rows are outside U-MRG-14K.** |
| In-distribution or OOD? | **The released `test` split is in-distribution**: it has the same five super-categories as its train split. The paper's OOD test set (Table 6) is **not released**. It can only be the 1,183 14K-test items in the other 10 super-categories: Table 6's 1,081 SFT refusals are 91.4% of 1,183, against the paper's "91% of OOD queries" (they would be 83.3% of 1,297). The released eval scripts run `load_dataset(path)['test']`, so `DATASET_NAME=U_MRG_6k` scores the in-distribution split, not Table 6's. The 6K-trained checkpoints are not released either. |
| Size and modalities | Train has 6,646 items in 2,724 volume/patient/image groups. Test has 1,297 items in 650 groups: CT 528, MRI 397, X-ray 160, endoscopy 85, ultrasound 53, dermoscopy 51, mammography 23. **There is no pathology, fundus or OCT**, in either split. |
| Scaling bug | **Present and identical to 14K.** Raw-parquet census of all 1,297 test items: **333 (25.7%) are mis-scaled.** 276 of these go out of bounds and 57 stay in bounds. The ID rule `×(1024/W, 1024/H)` predicts 1,297/1,297 correctly. Train: the ID rule flags 1,696/6,646 (25.5%). A viewer-mask check of 300 random train items finds 86 wrong (28.7%, Wilson 95% CI 23.8–34.0%), and the rule agrees on 300/300. This is the first mask-level confirmation of the rule on U-MRG *train*. |
| Overlap | **6K train is a subset of 14K train, so all 6,646 items are MedReasoner training images and targets.** 6K test is a subset of 14K test. 387/1,297 test items (29.8%) share a volume or patient with 14K train, the same flags as before. Within the 6K split, 374 test items share a volume with 6K train. 44 items of the derived OOD set share a CT volume with 6K train (SegRap 32, WORD 12), with 0 exact images. |
| Exchangeable with the 14K test? | **It is not an independent sample: it is a deterministic subset of the 14K test, selected by label.** The selection shifts composition: modality TV distance 0.14 against the full 14K test and 0.30 against the complement (χ² = 443, 9 dof, p ≈ 1e-89). Pathology, fundus and OCT are missing. |
| **(a) Extra calibration data for small cells?** | **No.** It contributes **0 new items** in every cell. OCT and fundus are absent. Its mammography (23), dermoscopy (51) and endoscopy (85) test items are the same 14K test items. Its train items in those modalities (142 / 260 / 425) are MedReasoner training items. |
| **(b) The shift experiment?** | **Yes, but only as an externally defined partition of the existing 14K test, not as extra data.** Calibrate on the five 6K super-categories and test on the other ten. That is a "new finding or anatomy type" shift, complementary to the cross-modality shift, and it needs no extra inference. Group-disjoint sizes (calibration → target): 1,060 items / 606 groups → 1,088 / 337. On the shared-clean subset: 277 / 193 → 381 / 142. Within one modality, only **MRI** has enough on both sides when restricted to clean items (§8). |
| By-product | **6K test ships colour images for 136 items** (all 85 endoscopy and all 51 dermoscopy) that are grey in 14K. Their **R and B channels are swapped**. After swapping back, ITU-R 601 luma reproduces the 14K grey image (MAE ≤ 0.52 grey levels). This is an ungated colour source for the `colour-restored` image variant. It includes the IMIS-family CVC-ClinicDB and PH2 items, which the UniBiomed mirror cannot provide (§7). |

---

## 1. Method

**Metadata.** All rows of both splits came from `datasets-server.huggingface.co/rows`, 100 per page, with back-off on 429: 67 train pages and 13 test pages. The same fields were kept as the 14K audit's `pull_rows.py`.

**Raw test parquet.** The file is `data/test-00000-of-00001.parquet`, 261,681,431 bytes. Its sha256 `2d93afa9…c6fc5dd` equals the HF LFS oid. Every row was decoded, giving:
- the mask's tight box;
- the corner error against the released `bbox_2d`;
- a per-axis scale fit;
- whether the GT points lie on the mask;
- colour;
- SHA-1 hashes of the image and mask bytes.

The same census was re-run on the two 14K test shards, and it reproduces the audit's 647 mis-scaled items exactly (647/647, 0 disagreements).

**Train masks.** 300 random train rows (seed 0) were checked through fresh viewer pages. The viewer serves masks as JPEG, so they were thresholded at 128. The 1.98 GB train parquet was not downloaded.

**Rules reused from the 14K audit.**
- **Mis-scaled:** any released box corner is more than 2 px from the mask's inclusive tight box.
- **ID keys:** the canonical (dataset, volume/patient/video or 2-D image) key, ported from `umrg_audit_scripts/idkeys.py`. The port reproduces the `volume_group` column of `umrg_test_item_flags.csv` on 2,480/2,480 items.
- **ID rule:** `released = correct × (1024/W, 1024/H)` for IMIS-tuple IDs whose W×H ≠ 1024², plus EndoVis `seq_*`, PH2 `IMD*` and SICAPv2 tiles. It reproduces 647/647 on the 14K test with 0 false positives, and 3,135 on 14K train as before.

**Derived OOD set.** "OOD (derived)" below means the 1,183 14K-test items whose super-category is not one of the five 6K super-categories (§3).

## 2. Identity with U-MRG-14K

| | 6K train | 6K test |
|---|---|---|
| Rows | 6,646 (unique IDs 6,646) | 1,297 (unique IDs 1,297) |
| ID found in 14K | 6,646 in **14K train**, 0 in 14K test | 1,297 in **14K test**, 0 in 14K train |
| Same prompt and GT box/points as the 14K row | 6,646 | 1,297 |
| Category label differs | 387: `kidney_left` → `left_kidney` (195), `kidney_right` → `right_kidney` (192). Spelling only; prompts and GT are identical. | 0 |
| 14K rows in the five super-categories | 6,646 of 6,646 (all) | 1,297 of 1,297 (all) |
| Masks | not decoded (train) | **1,297/1,297 byte-identical** to 14K |
| Images | not decoded (train) | 174 byte-identical. 987 grey images differ by ±1 grey level on ≤ 0.01% of pixels (60-item sample), which is negligible. **136 are colour in 6K but grey in 14K** (§7). |
| Image size | 840×840 (all) | 840×840 (all) |

So U-MRG-6K = U-MRG-14K restricted to super-category ∈ {abdomen anatomies (train 2,849 / test 569), neoplasm (1,307 / 256), non-neoplasm (1,249 / 230), lung (819 / 166), brain anatomies (422 / 76)}, with the 14K train/test assignment kept. Train has 53 category labels and test 49. After normalising the kidney spelling, every test category appears in train.

## 3. In-distribution or OOD

**What the paper says (App. D.3):**
- "we created a biased training set, U-MRG-6K, using 6K images from the 5 most frequent categories in U-MRG-14K. The remaining images from the other 9 categories served as the out-of-distribution (OOD) test set."
- The Table 6 caption: "Models are trained on U-MRG-6K (five frequent categories) and tested on unseen classes."
- "without explicit reasoning, it refused 91% of OOD queries". Table 6 reports SFT without reasoning at **# Ref. = 1081**.

**What was released, and what follows:**
- **The released `test` split is not the Table 6 set.** Its five super-categories are the same as train's, so it is an in-distribution test.
- **Table 6's OOD set is the 14K test minus 6K test, inferred from the refusal count.** That set is 1,183 items in 10 super-categories: heart 411, infection 190, histology structure 166, surgical instrument 110, vessel 84, eye 75, skeletal 72, fluid abnormality 53, oral 15 and neck 7. 1,081/1,183 = **91.4%**, which matches "91%"; 1,081/1,297 = 83.3% does not. This is an inference from one number; only the authors can confirm it.
- **The released eval code cannot reproduce Table 6.**
  - `scripts/eval_grounding.sh` has `# DATASET_NAME=U_MRG_6k`.
  - `eval.py` and `statistic.py` both read `load_dataset(data_path)['test']`, so with 6K they score the 1,297 in-distribution items.
  - The 6K-trained (OOD) checkpoints are not on the author's HF page (MedReasoner deep dive, §"not released").
- **The paper's description does not match the release:**
  - *"5 most frequent".* By 14K-train queries the top five are abdomen 2,849, heart 1,887, neoplasm 1,307, non-neoplasm 1,249 and infection 830. Lung is 7th (819) and brain 10th (422). By distinct images the top five are abdomen, neoplasm, non-neoplasm, heart and infection, with lung 6th and brain 8th. The released split swaps heart and infection for lung and brain.
  - *"other 9 categories".* The complement has 10 super-categories in test, and 11 in train (with ear).
- **For our frozen 14K-trained models, neither half is OOD.** They were trained on all 15–16 super-categories. The 6K partition is a shift between calibration and deployment populations, not a model-generalisation test.

## 4. Size and composition

Items per modality:

| Modality | 14K test | 6K test | OOD (derived) | 6K train | 14K train |
|---|---|---|---|---|---|
| CT | 804 | 528 | 276 | 2,725 | 3,958 |
| MRI | 681 | 397 | 284 | 2,031 | 3,457 |
| X-ray | 326 | 160 | 166 | 801 | 1,576 |
| Endoscopy | 195 | 85 (polyps) | 110 (EndoVis instruments) | 425 | 954 |
| Pathology | 166 | 0 | 166 | 0 | 828 |
| Ultrasound | 133 | 53 | 80 | 262 | 662 |
| Fundus | 84 | 0 | 84 | 0 | 390 |
| Dermoscopy | 51 | 51 | 0 | 260 | 260 |
| Mammography | 23 | 23 | 0 | 142 | 142 |
| OCT | 17 | 0 | 17 | 0 | 82 |
| **All** | **2,480** | **1,297** | **1,183** | **6,646** | **12,309** |
| Volume/patient/image groups | 987 | 650 | 381 | 2,724 | — |

The six calibration groups, shown as items/groups:

| Group | 6K test | OOD (derived) | 6K train |
|---|---|---|---|
| CT | 528/223 | 276/62 | 2,725/892 |
| MRI | 397/151 | 284/85 | 2,031/509 |
| XR+MG | 183/96 | 166/90 | 943/476 |
| ENDO+DERM+FUNDUS+OCT | 136/130 | 211/65 | 685/656 |
| PATH | 0 | 166/40 | 0 |
| US | 53/50 | 80/39 | 262/191 |

Test source families: BiomedParse 734, IMIS 343, SA-Med2D 200, PH2 20. There is no EndoVis, because surgical instruments fall in the OOD half.

## 5. Target-scaling bug

**Test: full raw-parquet census, 1,297 items.**
- **Mis-scaled: 333 (25.7%).**
  - Out of bounds: 276. In bounds: 57 (CT 34, ultrasound 23). No out-of-bounds item is consistent with its mask.
  - The flags match `umrg_test_item_flags.csv` on 1,297/1,297.
- **ID rule:** 1,297/1,297 correct.
- **IoU against the mask:**
  - Wrong items have IoU ≤ 0.334.
  - Consistent items have IoU ≥ 0.915.
  - After dividing by the fitted scale, every wrong item reaches IoU ≥ 0.961.
- **GT points on the mask, among wrong items:** 1/666 raw, 666/666 after rescaling.
- **By family:** IMIS 313/343, PH2 20/20, BiomedParse 0/734, SA-Med2D 0/200.
- **By modality:**

  | Modality | Mis-scaled |
  |---|---|
  | CT | 218/528 |
  | MRI | 51/397 |
  | Ultrasound | 24/53 |
  | Dermoscopy | 20/51 |
  | Endoscopy | 20/85 |
  | X-ray | 0/160 |
  | Mammography | 0/23 |

- **Masks:** all binary {0, 255}, none empty.

**Train.**
- **ID rule:** 1,696/6,646 (25.5%) predicted mis-scaled. 1,392 are out of bounds.

  | Modality | Predicted mis-scaled |
  |---|---|
  | CT | 1,127/2,725 |
  | MRI | 232/2,031 |
  | Ultrasound | 132/262 |
  | Endoscopy | 105/425 |
  | Dermoscopy | 100/260 |
  | X-ray | 0 |
  | Mammography | 0 |

- **Viewer-mask sample, 300 random rows:**
  - **86 wrong (28.7%)**, and the rule agrees on 300/300.
  - By family: IMIS 81/89 (the 8 correct ones are 1024² SegRap), PH2 5/5, BiomedParse 0/174, SA-Med2D 0/32.
  - Wrong items have IoU ≤ 0.253 and reach ≥ 0.966 after rescaling. Rule-negative items have corner error ≤ 1 px.
  - This confirms on train masks that about a quarter of U-MRG RL reward targets are wrong. The 14K audit could only infer that from IDs.

**Consequence:** the mask-derived corrected targets planned for `benchmark/` apply to 6K unchanged, keyed by item ID, because the 6K rows are the 14K rows.

## 6. Volume- and patient-level overlap

Items that share a volume, patient, video or 2-D image group (ID keys as in the 14K audit):

| Set | n / groups | with 14K train | exact image in 14K train | with 6K train | exact image in 6K train | with 14K test | with 6K test | with OOD (derived) |
|---|---|---|---|---|---|---|---|---|
| 6K test | 1,297 / 650 | **387 (29.8%)**: CT 233, MRI 137, US 17 | 0 | 374 (178 groups) | 0 | (is 14K test) | (self) | 237 |
| 6K train | 6,646 / 2,724 | 6,646 (is 14K train) | **6,646** | (self) | (self) | 867: CT 415, MRI 415, US 37 | 850 | 84 |
| OOD (derived) | 1,183 / 381 | 350 (29.6%) | 0 | **44**: SegRap2023 32/38, WORD 12/16 (skeletal 26, oral 14, neck 4) | 0 | (is 14K test) | 95 | (self) |

- **Train vs test leakage.** The 6K split inherits 14K's leakage. 374 of its test items (29%) come from volumes that also contributed 6K training slices: CT 220, MRI 137, US 17.
- **The paper's OOD set.** It has no exact image overlap with 6K train. 44 CT items come from SegRap/WORD volumes whose other organs were trained on, so "unseen classes" holds, but "unseen images" does not quite.
- **The two halves of the 14K test share 44 groups** (AMOS 15, COVID-QU-Ex 12, MSD BrainTumour 8, WORD 7, SegRap 2). These hold 237 6K-test items and 95 OOD items. A calibrate-on-one-half, test-on-the-other experiment must drop or reassign these groups to stay group-independent.

## 7. Exchangeability with the 14K test set

U-MRG-6K test **is** a 52.3% subset of the 14K test, chosen by a label (super-category). As a consequence:
- **Not new or independent.** It cannot be a second, independent draw from the 14K test distribution: every item is already in the 14K test.
- **Different composition from the full test.**
  - Modality total-variation distance: 0.142 against the full 14K test and 0.297 against the complement (χ² = 443.2, 9 dof, p ≈ 8e-90).
  - Six-group TV: 0.115 against the full test and 0.241 against the complement.
  - Source family TV: 0.096 and 0.202.
  - Pathology, fundus and OCT are absent; dermoscopy and mammography exist only in this half.
- **Some contamination rates are balanced between the halves:**

  | Rate | 6K test | Complement |
  |---|---|---|
  | MedReasoner volume leakage | 29.8% | 29.6% |
  | Mis-scaling | 25.7% | 26.5% |
  | Healthy/abnormal ratio (`health = Y`) | 46.9% | 48.4% |

- **MedPLIB's MeCoVQA same-volume rate is not balanced:** 50.5% against 22.9%. AMOS, WORD and the MSD tasks sit in the 6K half.
- **Shared-clean items** (`clean_shared_strict`) split 353 in 6K test and 421 in the complement (of 774). MedReasoner-clean items split 801 and 646.
- **Within the 6K half,** items are exactly the 14K items, so any Mondrian cell restricted to these super-categories is unchanged. This adds nothing.

### Colour images (by-product)
- **Which items.** 136 test images are colour in 6K and grey (R=G=B) in 14K.
  - Endoscopy 85: PolypGen 22, Kvasir-SEG 22, NeoPolyp 21, CVC-ClinicDB 20.
  - Dermoscopy 51: ISIC 20, PH2 20, UWaterloo 11.
- **Channel order.** The colour is stored **BGR as RGB**.
  - Mean RGB is 92/105/143 for dermoscopy and 44/61/97 for endoscopy, and the image-mean R exceeds B in only 1/136 images. Mucosa and skin render blue.
  - After swapping R↔B, PIL ITU-R 601 luma equals the 14K grey image: MAE median 0.36, max 0.52 grey levels. Unswapped luma gives MAE ≈ 8.9.
  - This is consistent with the 14K audit's finding that U-MRG grey equals the 601 luma of the true-colour source.
- **Use.** With the swap, this is a ready, ungated colour source for 136 of the 246 endoscopy and dermoscopy items in the 14K test. That covers:
  - CVC-ClinicDB (IMIS family) and PH2, which are not in the UniBiomed mirror;
  - plus the BiomedParse-family items.
- **Not covered:** EndoVis (110), fundus (84) and pathology (166).
- **Unverified:** 6K train images were not decoded.

## 8. Conclusions for the paper

### (a) Extra calibration data for small cells: no

| Cell | 14K test | 6K test (same items) | 6K train (all in 14K train) | **New items from 6K** |
|---|---|---|---|---|
| OCT | 17 | 0 | 0 | **0** |
| Mammography | 23 | 23 | 142 | **0** |
| Fundus | 84 | 0 | 0 | **0** |
| Dermoscopy | 51 | 51 | 260 | **0** |
| Endoscopy | 195 | 85 | 425 | **0** |

**Why the 6K train items cannot be used.** The 6K train rows (and U-MRG-14K train in general) are MedReasoner's RL training images with their own (partly wrong) reward targets. A frozen model's loss on its training items is not exchangeable with its loss on test items, so they cannot calibrate MedReasoner.

**For reference, 14K train in the small cells:**

| Cell | Items / groups | Share a group with the 14K test |
|---|---|---|
| OCT | 82 / 57 | 0 |
| Mammography | 142 / 76 | 0 |
| Fundus | 390 / 215 | 0 |
| Dermoscopy | 260 / 260 | 0 |
| Endoscopy | 954 / 406 | 529 (EndoVis) |

These are also in BiomedParse's training split wherever they are BiomedParse-family items: 6,517 U-MRG-train BiomedParse items are in BiomedParse train, per the 14K audit §3a. So they fail as a shared calibration pool for the model comparison too.

The small-cell problem therefore stays as the 14K audit left it: pool into the six groups, and on the clean subset treat PATH and US as out of scope for per-cell guarantees.

### (b) Shift experiment: usable as a partition, at no extra cost

U-MRG-6K gives a **second, externally defined shift axis** inside the existing 14K test: calibrate on the five 6K super-categories and evaluate the guarantee on the other ten. Two things make it attractive:
- **It is chosen by the dataset authors**, not by us, so it cannot be accused of being cherry-picked.
- **It needs no new inference.** All 2,480 items are already in the inference plan.

**Overall sizes**, as items/groups after dropping the 44 shared groups:
- All items: calibration 1,060/606 → target 1,088/337.
- Shared-clean: 277/193 → 381/142.
- MedReasoner-clean: 593 → 571.

**Same modality, different finding or anatomy.** Group-disjoint items/groups:

| Modality | Full test (cal → target) | Shared-clean (cal → target) | Usable? |
|---|---|---|---|
| **MRI** (brain, abdomen, tumours → heart, vessels, fluid) | 265/136 → 248/70 | **75/44 → 148/41** | Yes, on both full and clean. The calibration side clears n ≥ 44 for LTT at α = δ = 0.1 with 50% coverage. |
| CT (abdomen, lesions, lung → heart, vessels, skeletal, oral, neck, infection) | 447/206 → 243/45 | 91/58 → 26/5 | Full test only; the clean target has 5 groups. |
| X-ray (lung → infection, fluid) | 136/68 → 140/78 | 22/11 → 2/2 | Full test only. |
| Ultrasound (abdomen, lesions → heart, skeletal) | 53/50 → 80/39 | 7/6 → 80/39 | Calibration side too small. |
| Endoscopy (polyps → surgical instruments) | 85/79 → 110/10 | 28/27 → 0/0 | Target is all EndoVis, which is leaked for MedReasoner. Report only as a confounded example. |

**Caveats to state in the paper:**
- **The super-category shift is confounded with modality.** Pathology, fundus and OCT are only in the target; dermoscopy and mammography only in calibration. Report it per modality (MRI) as well as pooled.
- **For MedPLIB it is confounded with contamination** (50.5% vs 22.9% MeCoVQA same-volume). Use the clean subsets for any cross-model statement.
- **It is not the paper's Table 6 setting.** Our models saw all categories in training, so this measures calibration transfer, not generalisation to unseen classes. Reproducing Table 6 would need the unreleased 6K-trained checkpoints, or training, which is out of scope (frozen models only).
- **Group independence.** Drop the 44 shared groups, or assign each whole group to one side.

**Recommendation:**
- Use `umrg6k_role` in the CSV (`test` vs `ood_test_derived`) as a pre-registered super-category shift split, beside the CT/MRI → other-modalities shift.
- Do not add any U-MRG-6K item to the calibration pool.
- Separately, consider the R↔B-swapped 6K colour images for the `colour-restored` image variant (136 items).

**Add to the email to the authors (§7 of the 14K notes):**
- the released `U_MRG_6k` `test` split is the in-distribution split;
- the Table 6 OOD set (apparently the 1,183 complementary 14K-test items) is not released;
- the selected super-categories are not the five most frequent;
- the 6K colour images have R and B swapped.

## 9. `umrg6k_items.csv`

One row per U-MRG-6K item (6,646 train + 1,297 test), plus one row per derived OOD item (1,183), making 9,126 rows. Empty cells mean "not applicable" or "not checked".

**Identification**

| Column | Meaning |
|---|---|
| `umrg6k_role` | `train`, `test`, or `ood_test_derived` (the 14K test outside the five 6K super-categories; not a released split). |
| `umrg6k_row_idx` | Row in the HF 6K split (blank for derived OOD rows). |
| `id`, `modality`, `group6`, `supercategory`, `category`, `health` | As in the dataset. `group6` is the six-cell calibration partition. |
| `source_family`, `source_dataset`, `volume_group` | ID keys. `volume_group` is `<dataset>\|<case>`, the same unit as `umrg_test_item_flags.csv`. |
| `umrg14k_split`, `umrg14k_row_idx`, `identical_to_umrg14k_row` | The matching 14K row, and whether the prompt and GT box/points are identical. |
| `category_label_in_14k_differs` | 1 for the 387 kidney relabels. |

**Targets and images**

| Column | Meaning |
|---|---|
| `gt_box_released`, `gt_box_from_mask` | Released box, and the mask's inclusive tight box. |
| `mask_check` | `raw_parquet` (6K test and derived OOD), `viewer_jpeg` (300 train), or `none`. |
| `corner_err_px`, `iou_released_vs_mask`, `mis_scaled_mask`, `fitted_sx`, `fitted_sy`, `iou_after_rescale` | Results of the mask check. |
| `mis_scaled_id_rule` | ID-rule prediction (every row). |
| `released_target_out_of_bounds` | Released box or point is outside the 840×840 frame. |
| `image_pixels_identical_to_14k`, `image_max_abs_diff_vs_14k`, `image_colour_in_6k_bgr_swapped`, `mask_bytes_identical_to_14k` | 6K test only. |

**Overlap and contamination**

| Column | Meaning |
|---|---|
| `umrg14k_train_same_volume`, `umrg14k_train_slices_same_volume`, `umrg14k_train_exact_image` | Overlap with 14K train. |
| `umrg6k_train_same_volume`, `umrg6k_train_exact_image` | Overlap with 6K train. |
| `umrg14k_test_same_volume` (train rows only), `umrg6k_test_same_volume`, `ood_derived_same_volume` | Overlap with the other partitions. Blank where it would be trivially true. |
| `clean_MedReasoner`, `clean_MedPLIB`, `clean_shared_strict`, `mecovqa_same_volume` | Copied from `umrg_test_item_flags.csv` (test and derived OOD rows). |

## 10. Reproduction and open items

**Scripts.** These are in the session scratchpad, `/private/tmp/claude-501/-Users-yamanalrifai/45c5415f-bd3f-4df1-86cd-1f5f57bff0c3/scratchpad/build/umrg6k/scripts/`. That location is temporary; move them next to the 14K audit scripts if they should be kept.

| Script | What it does |
|---|---|
| `pull_rows_6k.py` | Viewer metadata. |
| `census_parquet_6k.py` | Mask census and hashes, run on the 6K and 14K test parquets. |
| `viewer_mask_sample.py` | 300-row train mask check. |
| `pixel_compare.py` | 6K vs 14K image pixels and colour. |
| `umrg_keys.py` | Typed port of `idkeys.py` plus the ID rule. |
| `assess_6k.py` | Writes the CSV and `summary.json`. |

Run them with `.venv/bin/python -I`. The downloaded data is in `…/build/umrg6k/data/`.

**Open items:**
- Only the authors can confirm that Table 6's OOD set is exactly the 1,183 complementary items. The 91.4% match is strong evidence, not proof.
- 6K train images were not decoded, so their colour and channel order are unchecked. Train masks were checked only on the 300-row viewer sample.
- No licence is stated on the 6K card. Treat it like 14K: academic, non-commercial (paper App. E.2).
