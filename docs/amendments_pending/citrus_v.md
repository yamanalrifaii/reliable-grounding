# Pending: §3.2 condition 1 assumes the public MeCoVQA-G+ release is training data; it is the test split

Written 2026-11-04, before any GPU run. No model output exists, from Citrus-V or any other model. Nothing here changes behaviour. The match was run as §3.2 and §8.1 item 4 say (`docs/checks/citrus_v_mecovqa_gplus.md`), and the Citrus-V decision was taken by §3.2 as written: **Citrus-V is excluded** from H2, H4–H7 and every ranking, because condition 2 is unmet. This note records why condition 1, as worded, cannot do what the plan expects of it. It proposes clarifying text for §16, which needs your approval (or rejection).

## What the plan assumes

- §3.2, condition 1: "the public MeCoVQA-G+ release (`jdh-algo/MeCoVQA-G-Plus`) has been matched against the U-MRG test set at volume level (the same procedure as the audit's MeCoVQA match)". The aim is that "a `clean_CitrusV` flag can be computed at `volume_group` level".
- §3.2, last sentence: the match "is still run before the first GPU run and its overlap reported, because it also documents Citrus-V's exposure".
- Both read the release as (part of) Citrus-V's segmentation training data. The 3 Nov audit said the same: "MeCoVQA-G+ … probably trained on".

## What the release is

- **It is the G+ test split, not training data.**
  - The Citrus-V paper (arXiv 2509.19090v2, §5.1.2) says: "We will release the MeCOVQA-G+ test set … 3,157 carefully curated text–segmentation pairs".
  - The release's only annotation file is `MeCoVQA_Grounding_test_merged_modified_v3.json`, with 3,157 records. That is the file the repo's `eval/eval_segmentation.py` uses as its default `--test_json`.
- **Every one of its 3,157 images comes from the original MeCoVQA *evaluation* files.**
  - 1,914 come from `MeCoVQA_Grounding_test.json`.
  - The rest come from the `zeroshot4grounding` sets: X-ray 654, MRI 313, ultrasound 169, fundus 83, endoscopy 24. The zero-shot PET file's 788 G+ images are all also in the Grounding test.
  - **0** are MeCoVQA-G train images, and 0 are new.
- **The G+ training split is not released,** and neither is the list of the 65,000 stage-4 segmentation samples.
  - Table 9 marks MedPLIB as zero-shot on G+ X-ray, endoscopy, MRI, ultrasound and fundus, but not Citrus-V. So Citrus-V's segmentation training covered those modalities, from sources that are not named.
- **The original MeCoVQA split is by slice, not by volume.** 885 of the 2,124 G+ volume/patient/image keys also have slices in MeCoVQA-G train. Being in a G+ test volume therefore says nothing either way about whether Citrus-V trained on other slices of that volume.

## Consequence

- **Condition 1 is satisfied procedurally, but not substantively.**
  - The match was run, and it validates against the audit: the same matcher reproduces the audit's MeCoVQA match on 2,480/2,480 items.
  - It finds 86 U-MRG test items (47 rule-V groups) sharing a volume, patient or image with G+, 5 of them the exact image.
  - But these are overlaps with Citrus-V's evaluation set. They are neither an upper nor a lower bound on its training exposure.
- **No public file can give a `clean_CitrusV` flag.** So even if condition 2 were met, a defensible `clean_CitrusV` would still need the G+ training list from the authors.

## Proposed amendment (for §16)

> **A-CitrusV-1 (2026-11-04, no GPU output seen).**
>
> *Condition 1 (§3.2).* The public MeCoVQA-G+ release (`jdh-algo/MeCoVQA-G-Plus` @ `ba754527`) is the G+ test split (3,157 records; all images from MeCoVQA's Grounding-test and zero-shot evaluation files). Its match against the U-MRG test set was run before the first GPU run (`docs/checks/citrus_v_mecovqa_gplus.md`). It is reported as **overlap with Citrus-V's evaluation set**, not as training exposure.
>
> *Inclusion.* Citrus-V can enter confirmatory analyses only if, before the first GPU run, the authors provide, at volume granularity:
> - (a) the image list of the G+ training split, or a statement that it equals re-annotated MeCoVQA-G train with no added volumes;
> - (b) the 65K stage-4 segmentation sample list, or its source datasets with case IDs;
> - (c) the CT volumes behind the nnU-Net/SegFormer3D and registration pseudo-labels (condition 2).
>
> `clean_CitrusV` would then exclude every rule-V `volume_group` exposed by (a)–(c) **or** by the public G+ test split. The G+ test split is included because the authors report their training-stage ablation on it (Table 12), and its split from MeCoVQA-G train is slice-level.
>
> *Otherwise* Citrus-V stays excluded, as decided under §3.2 v1.0, and appears at most as a supplementary full-test row labelled "contamination unknown".
>
> *Descriptive exposure (Table 1).* Citrus-V's row reports three name-key flags, labelled as proxies:
> - same volume as a public G+ (test) image: 86 items / 47 groups (5 exact);
> - same volume as a MeCoVQA-G train image (the lineage of G+ train): 538 / 139;
> - their union: 562 / 152.
>
> The caption states that name keys cannot see volumes re-hosted under other IDs. G+ contains AbdomenCT-1K and CT-ORG slices, which are built on KiTS19, LiTS and MSD volumes, and FLARE21/22 slices.

## Smaller points (no amendment needed; for your information)

- **No existing flag changes.** Five of the 86 G+ hits are not in the audit's `mecovqa_same_volume`:
  - SIIM-PTX `491_test_1_` and `705_test_1_` (exact image);
  - Kvasir-SEG `cju1dia8hvc6v098827mgffnm` and `cju7etr3y2p4t0801cdzjj8ab` (exact image);
  - one autoPET CT volume (`PETCT_65bd1a4c38…`).

  All five come from MeCoVQA's `zeroshot4grounding` files, which MedPLIB was only *evaluated* on. `clean_MedPLIB` and `clean_shared_strict` therefore stay as frozen. The four SIIM-PTX and Kvasir-SEG items are in `clean_shared_strict`. If Citrus-V were ever ranked, they would leave its shared subset, giving 765 / 340 instead of 769 / 344.
- **"Same procedure" is a lower bound.** The audit's name keys miss re-hosted copies of a volume:
  - G+ CT slices from AbdomenCT-1K (44), FLARE21/22 (16) and CT-ORG (53) may be KiTS/LiTS/MSD volumes that U-MRG holds under their original names. These are 117 U-MRG items in KiTS, MSD Liver, Pancreas and Spleen; 69 of them (KiTS 36, Pancreas 13, Spleen 20) carry neither the G+ nor any MeCoVQA flag.
  - G+ `Chest_Image_Pneum` (327 SIIM-ACR DICOM-UID images) cannot be compared with U-MRG's renamed SIIM-PTX items.

  Recorded in the check note (§5); no flag is derived from it.
- **§2.4's sentence "Citrus-V has no definable clean subset (§3.2)" remains true.**
- **No manifest line changes,** because no hashed file was edited. If you want §8.1 item 4 recorded in the manifest, append the sha256 of `docs/checks/citrus_v_mecovqa_gplus.md` and `docs/checks/citrus_v_mecovqa_gplus_items.csv` with a dated comment.
