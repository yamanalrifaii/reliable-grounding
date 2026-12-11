# Citrus-V: the MeCoVQA-G+ match against the U-MRG-14K test set (plan §3.2)

Checked 4 November 2026, before any GPU run. No model output exists.
- **Release:** [jdh-algo/MeCoVQA-G-Plus](https://huggingface.co/datasets/jdh-algo/MeCoVQA-G-Plus) at revision `ba7545270f1f0da413af71885d11443782036560` (last modified 2025-09-21). It is ungated and tagged `apache-2.0`; its card is empty (31 bytes). It holds one data file, `MeCoVQA-G+.tar.gz`: 5,172,203,520 bytes, LFS sha256 `e11c6e28…7939e5`.
- **Paper:** Citrus-V, [arXiv 2509.19090v2](https://arxiv.org/html/2509.19090) (24 Sep 2025): §3.1 Table 1, §3.2.3, §4.2 (training data), §5.1.2, Tables 9, 10 and 12.
- **Code:** [jdh-algo/Citrus-V](https://github.com/jdh-algo/Citrus-V) at `d3bb13da` (the commit the adapter pins), plus its three issues.
- **Model card:** `jdh-algo/Citrus-V-8B-v1.0` at `12f7d7f6`; the card is 51 bytes, licence only.
- **Compared against:**
  - `umrg_test_item_flags.csv` (3 Nov audit), with rule V applied through the frozen `docs/power/cell_counts.load_flags`;
  - the original MeCoVQA release (`MeCoVQA.zip`, 42,464,038 bytes, as used by the audit);
  - the audit's `meta/mecovqa_match_test.json`.

The per-item table is [`citrus_v_mecovqa_gplus_items.csv`](citrus_v_mecovqa_gplus_items.csv), described in §8. The scripts and inputs that regenerate it are in [`citrus_v_mecovqa_gplus_repro/`](citrus_v_mecovqa_gplus_repro/) (§9). A proposed clarification of §3.2 is in `docs/amendments_pending/citrus_v.md`.

---

## 0. Verdict

| Question | Answer |
|---|---|
| What is the public MeCoVQA-G+ release? | **The G+ *test* split, not training data.** It holds 3,157 records, the paper's "3,157 text–segmentation pairs", one record per image, with 3,623 segmentation turns. The images and masks are PNGs. The only annotation file is `MeCoVQA_Grounding_test_merged_modified_v3.json`, which is also the default `--test_json` of the repo's `eval/eval_segmentation.py`. The paper says "We will release the MeCOVQA-G+ test set". **The G+ training split is not released.** |
| Where do its images come from? | **All 3,157 are images of the original MeCoVQA *evaluation* files**, matched by exact SA-Med2D name. 1,914 come from `MeCoVQA_Grounding_test.json` (of its 1,921). The rest come from the `zeroshot4grounding` sets: X-ray 654, MRI 313, ultrasound 169, fundus 83 and endoscopy 24. The zero-shot PET file's 788 G+ images (783 PET and 5 CT slices of autoPET) are all also in the Grounding test. **0 are new and 0 are MeCoVQA-G train images.** But **885 of the 2,124 G+ volume/patient/image keys also have slices in MeCoVQA-G train**: the original split is by slice, not by volume. |
| Contents | PET 783, X-ray 654, CT 570, dermoscopy 561, MRI 313, ultrasound 169, fundus 83 and endoscopy 24 records. These come from 33 canonical source datasets and 2,124 volume/patient/image keys.<br>The tar holds 6,317 members: 3,157 image PNGs (5.15 GB, exactly the JSON's images), 3,157 mask PNGs (14.7 MB, one per image), the JSON, and two directory entries.<br>466 of the 3,623 mask references (multi-mask MRI turns) are not in the archive (§2). |
| **U-MRG test overlap (condition 1)** | **86/2,480 items (3.5%) in 47 rule-V volume groups** share a volume, patient or 2-D image with a G+ image. **5 are the exact image.**<br>By modality: **CT 63** (35 groups), **MRI 19** (8), endoscopy 2, X-ray 2. Dermoscopy, fundus, ultrasound, pathology, mammography and OCT have 0.<br>By source: autoPET 36, MSD BrainTumour 19, AMOS 8, VESSEL2012 8, MSD Liver 7, WORD 4, SIIM-PTX 2, Kvasir-SEG 2. |
| New relative to the audit? | **81 of the 86 are already MeCoVQA-exposed** (`mecovqa_same_volume`, the MedPLIB flag), and 62 are MeCoVQA-G *train* volumes. **5 are new:** SIIM-PTX 2 and Kvasir-SEG 2 (exact images), plus 1 autoPET volume. All five come from MeCoVQA's `zeroshot4grounding` files, which the audit did not match because MedPLIB never trained on them. 4 of the 5 are in `clean_shared_strict`. **No existing flag changes** (§4.4). |
| What the overlap means for Citrus-V | **Overlap with Citrus-V's evaluation set, not its training set.** Because the original split is slice-level, a G+ test volume can have other slices in G+ train, or not. The G+ match is therefore **neither an upper nor a lower bound** on Citrus-V's training exposure. The closest public proxy for G+ train is MeCoVQA-G train (`mecovqa_grounding_volume`: 538 items / 139 groups, all CT). Together with the G+ test flag that makes 562 / 152. |
| Condition 2 (CT pseudo-label sources at volume level) | **Unmet.** The paper describes the pipelines (nnU-Net/SegFormer3D auto-segmentation and VoxelMorph registration on CT, with radiologist review), but never names the CT data. The 65,000 stage-4 segmentation samples are not enumerated. Table 1 lists no segmentation dataset. The repo, model card and released datasets carry no training lists. GitHub issue #3 (2025-11-15, "Dataset used in the medical image grounding task") is open with 0 replies. (§6) |
| **§3.2 decision** | **Citrus-V is excluded from H2, H4–H7 and every ranking.** Condition 1 has been run (this note) and its overlap is reported; condition 2 is unmet. If Citrus-V is run anyway (it is last in the §14.2 rule-7 drop order), its full-test Dice may appear only in a supplementary row labelled "contamination unknown". No `clean_CitrusV` flag enters any analysis. |
| `clean_CitrusV` candidate set (descriptive only) | **C1**, not in a G+ volume group (the literal condition 1): **2,394 items / 921 groups**, pooled n_cal 459.<br>**C2**, also not a MeCoVQA-G train volume (proxy for G+ train lineage): **1,918 / 816**, n_cal 407.<br>Within `clean_shared_strict`, both give **765 / 340** (n_cal 168), against 769 / 344.<br>Neither is a clean subset, because G+ train, the 65K stage-4 list and the CT pseudo-label sources are unknown (§7). |

---

## 1. Method

**Listing before downloading.**
- The HF tree API lists three files: `.gitattributes`, `README.md` (31 bytes) and `MeCoVQA-G+.tar.gz` (5,172,203,520 bytes).
- Despite its name, **the archive is an uncompressed GNU tar**: it starts with the ustar header of `images/`. A tar has no index but is randomly accessible, so **the archive was never downloaded and no image was kept**. Instead:
  - **Annotation file.** It is the archive's last member: header at offset 5,170,199,040, 2,000,825 bytes, mtime 2025-09-21 08:31:09 UTC. It came from one 2 MiB range read at the tail and was saved alone. Its sha256 is `4774ed27f270c810c8d8c8318c4709827626a950ac3a9524c020e0c89b3c0856`.
  - **Member list.** Every member header was read with HTTP range requests: 1 KiB at each header (header, GNU long-name blocks, PNG signature and IHDR), and 64 KiB after small members. Each header's checksum was verified, the member list is contiguous from offset 0, and it ends at the end-of-archive marker (offset 5,172,200,448).
  - **Bytes read.** The pieces that completed read 66 MB in 3,184 range requests. Two stopped parallel attempts are not metered; their checksum resync scans ran through very large dermoscopy members. A request-timing bound puts them under 1 GB. Only header fields and PNG IHDR sizes were kept.
- Free disk before the work: 45 GiB, above the 10 GB floor.
- The only archive bytes written to disk were two range reads, both deleted after parsing: the first 4 MiB (to read the format) and the last 2 MiB. The extracted JSON was the only file kept. Header-walk bytes were parsed in memory.
- **The HF dataset viewer was not used for matching.** Its webdataset conversion is partial (3,500 rows). It also cuts keys at the first dot, which merges the 479 dotted names (CTPelvic1k, CTSpine1K, Chest_Image_Pneum) into 5 keys.

**Keying and matching:** the audit's procedure (`umrg_audit_scripts/mecovqa_match.py`), reimplemented in `gplus_match.py` with the audit's `idkeys.key` / `idkeys.samed` unchanged.
- **Same volume:** the test item's canonical (dataset, case) key equals that of some G+ image. "Case" is the volume, patient or video; for 2-D sources, it is the image itself.
- **Exact image:**
  - SA-Med2D-family test items: the identical SA-Med2D image name;
  - 2-D test items: the same as same volume;
  - IMIS 3-D items: the same (dataset, case, axis, slice);
  - BiomedParse 3-D items: not checkable, as in the audit.
- **Validation:** the same code, run on the original MeCoVQA train JSONs (Grounding, Region, Complex), reproduces the audit's `mecovqa_match_test.json` **on 2,480/2,480 items**: same-volume and exact-image sets identical, 926 and 128.
- **Rule V (§2.3):** the volume flag is propagated to the whole rule-V `volume_group`. No G+ image is from CVC-ClinicDB or PolypGen, so rule V changes nothing here. It is applied for consistency.
- **Volume groups:** in the audit flags, `volume_group` = `<dataset>|<case>` of `idkeys.key` for 2,480/2,480 items. Rule V then regroups the 27 overridden CVC-ClinicDB/PolypGen items.

## 2. What the release contains

**Tar members.** The walk lists 6,317 members. All 6,315 files have mtime 2025-09-21.

| Member | Count | Bytes | Notes |
|---|---|---|---|
| `images/*.png` | 3,157 | 5,148,593,978 | **Exactly the JSON's 3,157 images.** Per modality: CT ≤ 788 px; MRI 240 px; PET 400 px wide; ultrasound 580 × 420 (grey); X-ray up to 2,987 px (327 grey, 327 RGB); fundus about 2,000 px; dermoscopy up to 6,708 × 4,461 (42.6 MB). The other images are RGB PNGs. |
| `masks/*.png` | 3,157 | 14,716,057 | 8-bit grey, **one per image**. |
| `MeCoVQA_Grounding_test_merged_modified_v3.json` | 1 | 2,000,825 | Last member. |
| `images/`, `masks/` | 2 directories | — | |

**Mask references.** The JSON references 3,623 masks.
- 520 are written `masks_merged/…`, but the file sits in `masks/`; they resolve by basename.
- **466 are not in the archive.** These are the 2nd to 7th masks of the 218 multi-turn BrainTumour records.
- So the release can score 3,157 of its 3,623 segmentation turns as shipped. This does not affect the match, which uses image names.

**Annotation records.**
- Each record is `{id, image, conversations}`, with `image = images/<id>.png`.
- Each human turn asks to segment one target with a templated question, such as "Please segmenting the lesion in this image." Each gpt turn is `<SEG><mask>masks/<id>--NNNN_MMM.png</mask>`.
- 2,939 records have one turn pair. The 218 multi-turn records are all MSD BrainTumour MRI, with 2–7 masks each. That makes 3,623 segmentation turns in all.

| Modality | Records | Seg. turns | Volume/patient/image keys | Source datasets (canonical; images) |
|---|---|---|---|---|
| PET | 783 | 783 | 66 | autoPET 783 |
| X-ray | 654 | 654 | 654 | Chest_Image_Pneum (SIIM-ACR, DICOM UIDs) 327, SIIM-PTX (Kaggle export, `NNN_train_N_`) 308, covid_19_ct_cxr 19 |
| CT | 570 | 570 | 399 | Totalsegmentator 109, CTPelvic1k 96, CTSpine1K 53, CT_ORG 53, LUNA16 51, AbdomenCT1K 44, VerSe20 30, KiTS 20, MSD Liver 18, VerSe19 14, FLARE21 14, Parse22 14, AMOS 12, WORD 10, ATM2022 8, VESSEL2012 8, autoPET 5, MSD Pancreas 3, MSD HepaticVessel 2, FLARE22 2, Instance22 1, COVID19CT 1, StructSeg2019 1, BTCV Cervix 1 |
| Dermoscopy | 561 | 561 | 537 | ISIC (2016/2017/2018) 510, fusc2021 51 |
| MRI | 313 | 779 | 194 | MSD BrainTumour 313 |
| Ultrasound | 169 | 169 | 169 | ultrasound_nerve_segmentation 169 |
| Fundus | 83 | 83 | 83 | PALM19 83 |
| Endoscopy | 24 | 24 | 24 | Kvasir-SEG 24 |
| **All** | **3,157** | **3,623** | **2,124** | 33 canonical datasets (36 raw SA-Med2D names) |

- **Targets** (segmentation turns):
  - lesion: 788 (autoPET);
  - abnormal areas: 561 (dermoscopy);
  - pneumothorax: 327;
  - edema: 309 (BrainTumour);
  - pneumonia: 308;
  - nerve: 169;
  - BrainTumour sub-regions: 323;
  - optic-disc atrophy: 83;
  - lung: 95;
  - then organ, bone and vertebra classes.
- **Label oddity:** the 308 Kaggle-pneumothorax (`chest_x_ray_images_with_pneumothorax_masks`) records ask for "pneumonia". The same 308 images ask for "pneumonia" in MeCoVQA's `zeroshot4grounding/xray.json` too, so the "corrected all evident mis-alignments" claim (§5.1.2) does not cover it.
- **The paper's modality claim fits:**
  - Table 9 evaluates G+ by DER, CT, PET, X-ray, END, MR, US and FP (fundus photography).
  - MedPLIB is starred (zero-shot) exactly on X-ray, END, MR, US and FP, which are the MeCoVQA zero-shot files.

## 3. Lineage: G+ against the original MeCoVQA release

The comparison is by exact SA-Med2D image name; volumes use the audit's keys.

| Original MeCoVQA file | Records | Images | G+ images found in it | G+ volume keys sharing a volume with it |
|---|---|---|---|---|
| `test/MeCoVQA_Grounding_test.json` | 2,344 | 1,921 | **1,914** | 1,000 |
| `zeroshot4grounding/pet.json` | 800 | 800 | 788 (all also in Grounding test) | 69 |
| `zeroshot4grounding/xray.json` | 654 | 654 | **654** | 654 |
| `zeroshot4grounding/mr.json` | 313 | 313 | **313** | 194 |
| `zeroshot4grounding/ultrasound.json` | 169 | 169 | **169** | 169 |
| `zeroshot4grounding/fundus.json` | 83 | 83 | **83** | 83 |
| `zeroshot4grounding/endoscopy.json` | 24 | 24 | **24** | 24 |
| `train/MeCoVQA-Grounding.json` | 100,482 | 37,424 | **0** | **885** |
| `train/MeCoVQA-Region.json` | 126,661 | 67,398 | 0 | 1,079 |
| `train/MeCoVQA-Complex.json` | 272,455 | 65,895 | 0 | 1,071 |

- G+ test = MeCoVQA-G test (1,914 of its 1,921 images kept) ∪ the five non-PET zero-shot files, with 0 new images.
- The paper calls G+ "re-annotated and expanded" (§5.1.2). For the released test split, "expanded" means the zero-shot files were added. Masks were not compared.
- **What follows for G+ *train*:**
  - It is presumably the re-annotated MeCoVQA-G train. MeCoVQA-G train is CT, dermoscopy and PET only.
  - It must also include training data for X-ray, endoscopy, MRI, ultrasound and fundus, because Table 9 does not star Citrus-V there. Those sources are not named.
  - The MeCoVQA-G split shares 885 volumes between train and test. So the G+ test match cannot separate "volume trained on" from "volume held out".

## 4. Match against the U-MRG-14K test set

Groups are rule-V `volume_group`s.

### 4.1 By modality

| Modality | Items / groups | From a dataset present in G+ | **G+ same volume** (items / groups) | **G+ exact image** | MeCoVQA-G train volume (audit) | G+ or MeCoVQA-G train |
|---|---|---|---|---|---|---|
| CT | 804 / 268 | 506 | **63 / 35** | 1 | 538 | 539 |
| MRI | 681 / 221 | 190 ¹ | **19 / 8** | 0 | 0 | 19 |
| X-ray | 326 / 158 | 21 | **2 / 2** | 2 | 0 | 2 |
| Endoscopy | 195 / 70 | 22 | **2 / 2** | 2 | 0 | 2 |
| Pathology | 166 / 40 | 0 | 0 | 0 | 0 | 0 |
| Ultrasound | 133 / 89 | 0 | 0 | 0 | 0 | 0 |
| Fundus | 84 / 45 | 0 | 0 | 0 | 0 | 0 |
| Dermoscopy | 51 / 51 | 20 | 0 | 0 | 0 | 0 |
| Mammography | 23 / 16 | 0 | 0 | 0 | 0 | 0 |
| OCT | 17 / 10 | 0 | 0 | 0 | 0 | 0 |
| **All** | **2,480 / 968** | **759** ¹ | **86 / 47** | **5** | **538** | **562** |

¹ This column is defined at dataset level, in any modality (§8). For MRI that overstates the exposure. 138 of the 190 MRI items are AMOS MRI, but every G+ AMOS image is a CT slice (`ct_00--AMOS2022`, 12 images). Only MSD BrainTumour (52 items) is an MRI source that G+ holds as MRI. Counting a source only where G+ has it in the item's own modality gives MRI **52** and All **621**. The other rows do not change.

By group6 cell: CT 63/35, MRI 19/8, XR+MG 2/2, ENDO+DERM+FUNDUS+OCT 2/2, PATH 0, US 0.

### 4.2 By source dataset (every U-MRG source that occurs in G+)

| U-MRG source | Items / groups | G+ same volume | G+ exact | Origin of the matching G+ images | MeCoVQA-G train volume |
|---|---|---|---|---|---|
| autoPET | 46 / 34 | **36 / 25** | 1 | Grounding test (= zero-shot PET) | 45 |
| MSD BrainTumour | 52 / 19 | **19 / 8** | 0 | zero-shot MRI | 0 |
| AMOS | 214 / 22 | 8 / 1 | 0 | Grounding test | 76 |
| VESSEL2012 | 34 / 12 | 8 / 3 | 0 | Grounding test | 34 |
| MSD Liver | 31 / 14 | 7 / 4 | 0 | Grounding test | 31 |
| WORD | 178 / 33 | 4 / 2 | 0 | Grounding test | 169 |
| SIIM-PTX | 21 / 18 | 2 / 2 | **2** | zero-shot X-ray | 0 |
| Kvasir-SEG | 22 / 20 | 2 / 2 | **2** | zero-shot endoscopy | 0 |
| KiTS | 36 / 15 | 0 | 0 | — | 0 |
| COVID19CT | 45 / 5 | 0 | 0 | — | 24 |
| MSD Pancreas | 30 / 14 | 0 | 0 | — | 17 |
| MSD HepaticVessel | 10 / 7 | 0 | 0 | — | 3 |
| ISIC | 20 / 20 | 0 | 0 | — | 0 |
| Instance22 | 20 / 17 | 0 | 0 | — | 2 |

**The five exact images:**
- SIIM-PTX `491_test_1_` and `705_test_1_`;
- Kvasir-SEG `cju1dia8hvc6v098827mgffnm` and `cju7etr3y2p4t0801cdzjj8ab`;
- autoPET `PETCT_53a0610615…--z_0182`. U-MRG labels this item CT, but its ID is a `pet_00` slice.

### 4.3 Within the evaluation subsets (rule V)

| Subset | Items | G+ same volume (items / groups) | Sources |
|---|---|---|---|
| `clean_MedReasoner` | 1,425 | 42 / 21 | MSD BrainTumour 19, AMOS 8, MSD Liver 7, autoPET 4, SIIM-PTX 2, Kvasir-SEG 2 |
| `clean_MedPLIB` | 1,549 | 5 / 5 | SIIM-PTX 2, Kvasir-SEG 2, autoPET 1 |
| `clean_shared_strict` | 769 | 4 / 4 | SIIM-PTX 2, Kvasir-SEG 2 |

### 4.4 Consequences for the existing flags: none

- The five G+ hits outside `mecovqa_same_volume` come from MeCoVQA's `zeroshot4grounding` files.
  - MedPLIB was evaluated on those files, not trained on them, so `clean_MedPLIB` is correct as frozen.
  - `clean_shared_strict` is defined over MedReasoner, MedPLIB, BiomedParse and UniBiomed, not Citrus-V, so it is unchanged too.
- `items.jsonl`, the flags CSV and the manifest are untouched.

## 5. What name keys cannot see

The audit's procedure compares IDs. G+ contains datasets that re-host older public volumes under new IDs. Such overlaps are invisible to it, so the counts in §4 are lower bounds *for the G+ test split*.
- **Composite abdominal CT.**
  - AbdomenCT-1K (44 G+ images, 20 cases `Case_000NN`) was built by "augmenting the existing single organ datasets". Its README credits KiTS19, LiTS, the Medical Segmentation Decathlon and NIH Pancreas.
  - FLARE21 (14 images, `train_NNN`) and FLARE22 (2) are drawn from similar public pools (not re-checked here).
  - CT-ORG (53 images, `volume-N`) was built on the LiTS challenge: "around 130 out of the 140" scans (Rister et al. 2020, PMC7658204). MSD Liver is the LiTS training set. If CT-ORG keeps LiTS numbering (not verified), 3 more U-MRG MSD Liver groups (cases 81, 86, 87) would match. All 31 MSD Liver items are MeCoVQA-G train volumes anyway.
  - U-MRG items exposed to this blind spot: MSD Liver 31, MSD Pancreas 30 and MSD Spleen 20, i.e. **81 items in 37 groups**. **33 of them** (MSD Pancreas 13 in 7 groups, MSD Spleen 20 in 9 groups) carry no G+ or MeCoVQA flag.
  - **U-MRG's 36 KiTS items are not exposed.** They are cases 501–585 (15 groups), which exist only in KiTS23: the 2023 release added cases 400–588 to the KiTS19/21 cases 0–299. AbdomenCT-1K (built on KiTS19), FLARE21/22 and CT-ORG all predate KiTS23, so none of them can hold a KiTS case above 299. G+'s own 20 KiTS images keep their native names (cases 33–293), so the name keys already see them; none matches. Every KiTS image in MeCoVQA train and test is also a case ≤ 299.
- **SIIM pneumothorax.** G+ `Chest_Image_Pneum` (327 X-rays) uses the SIIM-ACR DICOM UIDs. U-MRG's 21 SIIM-PTX items use the Kaggle export names (`NNN_test_N_`), and only the Kaggle-named G+ subset (308) is comparable. Both appear to derive from the SIIM-ACR challenge data; that lineage was not re-checked here. 19 SIIM-PTX items are unflagged.
- **COVID X-rays.** G+ `covid_19_ct_cxr` (19) has file names like the ieee8023 covid-chestxray collection (e.g. `covid-19-pneumonia-12`, `ajr…pdf-001`). U-MRG's COVID19-Radiography (161) and COVID-QU-Ex (66) items carry their own IDs, so they cannot be compared.
- **No risk:**
  - CTPelvic1k and CTSpine1K in G+ carry only TCIA-style UIDs (`1.3.6.1.4.1.9328.50.4.*`, CTPelvic1K "dataset2"); no U-MRG source uses such IDs.
  - LUNA16 is a LIDC-IDRI subset, and U-MRG test has no LIDC items.
  - Totalsegmentator, VerSe, Parse22, ATM2022, StructSeg, PALM19, fusc2021 and ultrasound-nerve are not U-MRG test sources.

## 6. Condition 2: are the CT pseudo-label sources named?

No. Everything public was checked.
- **Paper §3.2.3 (Fig. 8):**
  - "Off-the-shelf nnU-Net and SegFormer3D checkpoints, pre-trained on large public corpora, generate initial segmentation masks". The images they are applied to are not named.
  - A "VoxelMorph-based registration engine … propagates the template segmentation to the moving space" of "a moving CT". The CT is not named.
  - §3.1.2's "Annotations" paragraph says the same of "the filtered imaging data".
- **Paper §4.2 (Training Stages):** "Stage-4 utilized 65,000 medical multimodal samples for image segmentation training … over 14 different imaging modalities". No list or per-dataset count is given; Fig. 14 shows only the modality distribution.
- **Paper Table 1:** it lists caption, VQA, text and general corpora only. No segmentation dataset appears in it.
- **Paper Table 10:** Citrus-V is compared with supervised U-Nets on 8 MedSegBench test subsets:
  - ISIC2016, Kvasir, IDRiD, COVID-QU-Ex, PROMISE12, MosMedPlus, UltrasoundNerve, TNBC nuclei.

  Whether their training splits were used is not stated. Three of them are U-MRG test sources (ISIC 20, Kvasir-SEG 22, COVID-QU-Ex 66 items), so dataset-level exposure is possible but undocumented.
- **Repo `d3bb13da`:**
  - the README's "Prepare Your Custom Data" points to the generic ms-swift docs;
  - no data list or dataset config exists;
  - the eval scripts' default paths are the authors' internal `/mnt/...` files.
- **Issues:**
  - #3 (2025-11-15) asks which dataset was used for grounding; it is open with no reply.
  - #1 asks for the data format.
  - #2 is about coordinates.
- **HF:**
  - the model card is empty;
  - the other released datasets, `MedXray-CoT` and `MedDocBench`, are not segmentation training data;
  - the G+ repo has no discussions.

## 7. Decision (§3.2) and the `clean_CitrusV` candidate set

**Decision, under §3.2 as written:**
- Condition 1 is run, and its overlap is reported (this note; §8.1 item 4).
- **Condition 2 is unmet.**
- **Citrus-V is excluded from H2, H4–H7 and every ranking.** The ranked set of §9.2 is MedReasoner-Soft, MedReasoner-Hard, MedPLIB and LISA.
- Citrus-V is optional and last in the §14.2 rule-7 drop order. If it is run anyway, its full-test Dice may appear in a supplementary row labelled "contamination unknown".
- §2.4's "Citrus-V has no definable clean subset" stands.

**Why condition 1 cannot yield a clean flag.** The public release is the G+ test split, so a G+ match measures overlap with Citrus-V's evaluation data. Even if condition 2 were met, a defensible `clean_CitrusV` would need the G+ train list from the authors. The proposed clarification of §3.2 is in `docs/amendments_pending/citrus_v.md`.

**Candidate sets, for the record.** They are descriptive only and enter no analysis. Rule-V groups are used, and n_cal = Σ_cells ⌊groups/2⌋ as in §10.2.

| Set | Definition | Items / groups | CT | MRI | XR+MG | ENDO+DERM+FUNDUS+OCT | PATH | US | n_cal (pooled) |
|---|---|---|---|---|---|---|---|---|---|
| full | all | 2,480 / 968 | 804 | 681 | 349 | 347 | 166 | 133 | 483 |
| **C1** | not in a G+ volume group | **2,394 / 921** | 741 | 662 | 347 | 345 | 166 | 133 | 459 |
| **C2** | C1 and not a MeCoVQA-G train volume | **1,918 / 816** | 265 | 662 | 347 | 345 | 166 | 133 | 407 |
| C1 ∩ `clean_shared_strict` | | 765 / 340 | 117 | 289 | 95 | 118 | 59 | 87 | 168 |
| C2 ∩ `clean_shared_strict` | | 765 / 340 | 117 | 289 | 95 | 118 | 59 | 87 | 168 |
| `clean_shared_strict` | (reference) | 769 / 344 | 117 | 289 | 97 | 120 | 59 | 87 | 170 |

- n_cal by cell: C1 116 / 106 / 86 / 87 / 20 / 44; C2 64 / 106 / 86 / 87 / 20 / 44.
- **C2 is the stricter of the two public proxies.** The plan would have used it only had condition 2 been met and the authors confirmed that G+ train = re-annotated MeCoVQA-G train with no added volumes. Neither is the case.
- **Remaining unknowns, invisible to both sets:**
  - G+ train additions in X-ray, endoscopy, MRI, ultrasound and fundus;
  - the 65K stage-4 list;
  - the CT pseudo-label volumes;
  - MedSegBench train splits;
  - the re-hosted volumes of §5.

## 8. `citrus_v_mecovqa_gplus_items.csv`

One row per U-MRG-14K test item (2,480), in `row_idx` order.

| Column | Meaning |
|---|---|
| `row_idx`, `id`, `modality`, `group6`, `source_family`, `source_dataset` | As in `umrg_test_item_flags.csv`; `group6` is the six-cell calibration partition (§2.5). |
| `volume_group` | Rule-V volume group (§2.3): `<dataset>\|<case>`, or the overridden video group. |
| `gplus_dataset_present` | 1 if the item's canonical source dataset occurs among the G+ images (dataset level only, in any modality: the 138 AMOS MRI items are 1 although G+ holds only AMOS CT; see §4.1, note ¹). |
| `gplus_same_volume` | 1 if some G+ image has the item's (dataset, case) key (audit procedure). |
| `gplus_same_volume_images` | Number of G+ images with that key. |
| `gplus_same_volume_origin` | Original MeCoVQA file(s) of those G+ images: `MeCoVQA-G-test`, `MeCoVQA-zs-<modality>`; `;`-separated. |
| `gplus_exact_image` | 1 if the identical image (or IMIS slice) is in G+ (audit procedure; BiomedParse 3-D items are not checkable and are 0). |
| `gplus_same_volume_group` | `gplus_same_volume` propagated to the rule-V `volume_group` (equal to it here). |
| `mecovqa_grounding_volume`, `mecovqa_same_volume` | Copied from the audit flags (rule V for `mecovqa_same_volume`): same volume as a MeCoVQA-G train image / as any MeCoVQA train image. |
| `clean_MedReasoner`, `clean_MedPLIB`, `clean_shared_strict` | Rule-V clean flags (`cell_counts.load_flags`). |
| `clean_CitrusV_candidate_c1` | 1 − `gplus_same_volume_group`. **Descriptive; not a clean flag** (§7). |
| `clean_CitrusV_candidate_c2` | C1 and `mecovqa_grounding_volume == 0`. **Descriptive; not a clean flag.** |

## 9. Reproduction and open items

The match was first run from the session scratchpad (`/private/tmp/claude-501/-Users-yamanalrifai/45c5415f-bd3f-4df1-86cd-1f5f57bff0c3/scratchpad/`), which is temporary. The scripts and the two G+ inputs have since been copied into [`citrus_v_mecovqa_gplus_repro/`](citrus_v_mecovqa_gplus_repro/) (copied 2026-11-04; `SHA256SUMS` there). The scripts are under `scripts/` and the inputs under `inputs/`, kept apart as downloaded data should be.

**Every input to the CSV.** Moving the scripts alone would not be enough to regenerate it.

| Input (`gplus_match.py` argument) | Persistent location | sha256 |
|---|---|---|
| G+ annotation JSON (`--gplus-json`) | `citrus_v_mecovqa_gplus_repro/inputs/MeCoVQA_Grounding_test_merged_modified_v3.json` (Apache-2.0; 2,000,825 bytes) | `4774ed27f270c810c8d8c8318c4709827626a950ac3a9524c020e0c89b3c0856` |
| Tar member list (`--tar-members`) | `citrus_v_mecovqa_gplus_repro/inputs/tar_members_all.jsonl` (header fields only) | `673baeea0a903a6abf45fe8e4a23f08eecaa8bdb87755746e1ff25419718ed0a` |
| Original MeCoVQA (`--mecovqa`) | **Not persisted** (41 MB). `MeCoVQA.zip` (42,464,038 bytes) from the audit's Drive link (`umrg_bug_and_contamination.md`, line 182) | zip `38bfebd5d1bca33ff31135b743933c765b88ef55902720a99936572c642111f9` |
| Audit flags (`--flags`) | `<notes>/umrg_test_item_flags.csv` | `939408e04c4fed4702d3acc39bdc8e5a816572f30f2548fd428dea9d9d436f1c` |
| Audit keying (`--audit-scripts`) | `<notes>/umrg_audit_scripts/idkeys.py` | `067cde8f6b41b66ca93be0dba2356fa0cbf2391329b4dfcb00789f58174b3951` |
| Audit MeCoVQA match (`--audit-meta`) | `data/umrg14k/meta/mecovqa_match_test.json` | `c3545522fe50b127faa3c8fe7986a2ea151d6931b930ea488a63e7a215b7ee7c` |
| Rule-V loader and overrides (`--repo`) | `docs/power/cell_counts.py`, `docs/power/outputs/video_source_overrides.csv` | `48605f877495c9a14581fbf68755fe5ff1da5eb2095a0fa747ed31dd8541942d`, `8d40dd89a7ca691f270b12798f1001e126d719c340163ec4ddd9b43d87cdb607` |
| **Output** | `citrus_v_mecovqa_gplus_items.csv` | `87dbef5fb977fddca8dbcd82a266c979029de20664362b558d406eb5f6838411` |

- **MeCoVQA extraction.** Only the `MeCoVQA/` tree of the zip was extracted, without its `__MACOSX/` entries; `gplus_match.py` lists `zeroshot4grounding/`, so AppleDouble files in it would break the run. The ten JSONs it reads match the zip byte for byte. Full sha256 of the three it uses for validation: `train/MeCoVQA-Grounding.json` `46d6b86a52f7c38def76a39513dc90d881de2b032084018fef818fb1f013b0dd`, `train/MeCoVQA-Region.json` `4f4a4b83ed651fd1aae8d2bdbaa26bdff838b54cc8eb1802741ead95557d4a7c`, `train/MeCoVQA-Complex.json` `72ee09981ded16d85ef363df80bf73820c4f5e6e75b25f6bf1f36650aab5f6b3`.
- **Re-run check (2026-11-04).** The persisted `scripts/gplus_match.py` was run on the persisted `inputs/` and the scratchpad MeCoVQA extraction. It passed the audit validation (0 mismatches) and **reproduced `citrus_v_mecovqa_gplus_items.csv` byte for byte**. Its `summary.json` equals the first run's as data. Only the key order of a few counters differs, because `-I` randomises the string hash seed and those counters iterate over sets.
- **Not persisted, and not inputs to the CSV:** the paper HTML and text, the GitHub README, tree listing and two eval scripts (read, never run), the HF dataset and model cards, and the AbdomenCT-1K README and CT-ORG record cited in §5. They stay in `…/scratchpad/build/citrus-gplus/`. They are the evidence for §2, §5 and §6; the paper, repo, cards and release can be re-fetched at the revisions in the header.

| Script (`citrus_v_mecovqa_gplus_repro/scripts/`) | What it does |
|---|---|
| `tar_head.py` | Gzip-decoding lister of the first members from a byte prefix (format probe; not used for the member list). |
| `tar_walk.py`, `tar_walk_par.py`, `tar_walk_fill.py`, `tar_walk_lib.py` | Range-request header walk of the tar: sequential, then parallel segments with checksum resync, then gap fills from known header offsets. Together with `merge_members.py`, they produce `inputs/tar_members_all.jsonl`. |
| `merge_members.py` | Merges the walk and checks contiguity and the end-of-archive marker. |
| `parquet_keys.py`, `page_viewer.py` | Viewer and parquet-conversion key listing (diagnostic only; not used for matching). |
| `html2txt.py` | Paper HTML → text. |
| `gplus_match.py` | Validation against the audit's MeCoVQA match, G+ lineage, the U-MRG match, rule V, the CSV and `summary.json`. |

- Run them with `.venv/bin/python -I`, from the repository root.
- `<notes>` below is `<the authors' audit notes, not released>`. `<MeCoVQA>` is the `MeCoVQA/` directory of the zip, extracted as described above.
- Command to regenerate the CSV from the persisted copies (as in the re-run check):

```
R=docs/checks/citrus_v_mecovqa_gplus_repro
.venv/bin/python -I $R/scripts/gplus_match.py --audit-scripts "<notes>/umrg_audit_scripts" --repo . \
  --flags "<notes>/umrg_test_item_flags.csv" --audit-meta data/umrg14k/meta \
  --mecovqa <MeCoVQA> \
  --gplus-json $R/inputs/MeCoVQA_Grounding_test_merged_modified_v3.json \
  --tar-members $R/inputs/tar_members_all.jsonl \
  --out-csv <out>/items.csv --out-json <out>/summary.json
cmp <out>/items.csv docs/checks/citrus_v_mecovqa_gplus_items.csv
```

- **Still to do, by you:** keep a copy of `MeCoVQA.zip` (sha256 above) somewhere persistent, for example next to the audit scripts. Without it, the CSV can be regenerated only after re-downloading the zip from the Drive link, if that link still serves the same file.

**Open items:**
- Ask the Citrus-V authors for the G+ train image list, the stage-4 65K list, and the CT volumes behind the pseudo-labels. Only those can make Citrus-V rankable (§3.2; `docs/amendments_pending/citrus_v.md`).
- If the lists arrive *after* the first GPU run, §14.2 rule 6 applies.
- The SIIM-ACR ↔ Kaggle-SIIM and CT-ORG ↔ LiTS identities (§5) are unverified. They only matter if Citrus-V is ever ranked.
