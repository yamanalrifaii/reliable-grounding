# Pre-registered analysis plan: reliable language-driven medical grounding (paper 1)

| | |
|---|---|
| Version | 1.0 (frozen) |
| Frozen on | 2026-11-04, before any GPU inference and before any model output on U-MRG-14K exists in this project |
| Scope | One paper: (1) contamination-aware re-evaluation on a target-corrected U-MRG-14K; (2) a distribution-free selective guarantee on mask quality, certified at volume level; (3) which abstention signal makes it useful, and whether it holds per modality and under shift |
| Inputs this plan depends on | `umrg_test_item_flags.csv` (sha256 `939408e0…436f1c`); the rule-V overrides `docs/power/outputs/video_source_overrides.csv` (§2.3); `benchmark/items.jsonl` (sha256 `79b6c49a…aa45940`) and `benchmark/README.md`; `schema/predictions.md`; the check notes `umrg_bug_and_contamination.md`, `baselines_compute.md`, `novelty.md` (3 Nov 2026); `docs/checks/competitors.md`, `competitors_scholar_addendum.md`, `umrg6k.md` (+ `umrg6k_items.csv`), `colour_restoration.md` (4 Nov 2026); the power analysis in `docs/power/` |
| Integrity | sha256 of this file, of every power script and output, and of every input above is recorded in `docs/power/outputs/prereg_sha256.txt` at freeze time. Hashes that can only exist later (adapter prompt-builder outputs, `rgcal` at code freeze) are appended there before the first GPU run or before the first real cache is read, respectively (§8.1). |
| Amendments | Only by appending to §16 with date, reason, and a statement of whether any GPU output had been seen. Nothing above §16 is edited after freeze. |

Every number in this plan that describes the data comes from the audit notes, `benchmark/`, or `docs/power/cell_counts.py`. Every number about expected power comes from `docs/power/power_ltt.py` (seed 20261104), `validity_sim.py` (seed 20261111) or `decision_tree_power.py` (seed 20261117). No model output was used. A builder draft of this plan was reviewed internally before freezing; Appendix B records what that review changed.

---

## 0. Decisions at a glance

| Decision | Choice | Where justified |
|---|---|---|
| Primary model | MedReasoner-Soft-7B → frozen MedSAM2, box + 2 points (joint) prompt, greedy chain | §3 |
| Primary guarantee | Among answered queries, P(Dice < τ) ≤ α, with probability ≥ 1 − δ over the calibration draw | §10.1 |
| Primary (τ, α, δ) | **(0.5, 0.20, 0.10)** | §10.5 |
| Primary population | `clean_MedReasoner` after rule V: **1,425 items / 601 volume groups**, n_cal = **299** (benchmark-package flags: 1,447 / 623; rule V moves 22 video-leaked colonoscopy items out) | §2.3–§2.4 |
| Exchangeable unit | Volume/patient/video group; **one item per calibration volume**; 50/50 volume split stratified by group6 cell | §10.2 |
| Certification | Learn-then-Test, exact binomial p-values conditional on the answered count, fixed sequence on a **fixed grid** (the deployment half's label-free score quantiles, c_j = j/100) **starting at the pre-registered j0** (first c_j with c_j·n_cal ≥ 1.5·m0(α, δ); j0 = 6 at the primary), i.e. `rgcal` `start="top"` on the truncated grid. **No monotonicity assumption.** | §10.3 |
| Primary signal | K = 8 chain mask agreement, S_agree = mean_k Dice(M_0, M_k) | §11.1 |
| Primary endpoint | C̄ = mean certified coverage over R = 200 volume-level splits, with f₊ = fraction of splits that certify anything | §10.6 |
| **Decision tree** | Branch A (C̄ ≥ 0.10 and f₊ ≥ 0.50), B (C̄ ≥ 0.02 and f₊ ≥ 0.50, not A), C (vacuous: otherwise). What is reported and how the paper is framed is fixed per branch. | §14.1 |
| Expected branch | AUROC 0.80 (planning): P(C) = 0.68, P(B) = 0.26, P(A) = 0.07. AUROC 0.85: P(A) = 0.60. AUROC 0.90: P(A) = 0.96. With 15% confidently-wrong errors: P(C) = 0.99 at AUROC 0.80 and 0.94 at 0.90 | §10.5, `decision_tree_summary.md` Table L |
| Key secondary endpoint | Simultaneous certified selective-risk upper bounds U_c at 10 fixed coverages (τ = 0.5; non-vacuous by construction) | §10.7 |
| Main result in branch C | The **certified-coverage frontier** over (τ, α): simultaneous bounds U(τ, c) for τ ∈ {0.1, 0.3, 0.5, 0.7}, c ∈ C10, at level δ/40 | §10.8a |
| Guarantees with other semantics | CRC joint risk (α_J ∈ {0.05, 0.10}) and Conformal Alignment FDR (0.20), always reported, never conflated with the primary | §10.10 |
| Leaky calibration | Calibration on `full` (includes MedReasoner training volumes): sensitivity analysis only, in every branch | §10.11 |
| Signals compared (H4) | S_agree vs S_conf, S_ent, **S_pace** (place-value-weighted coordinate-digit entropy, PACE), S_iou; Holm over 4. S_sdc (Soft Dice Confidence) is a pre-specified secondary signal | §11.1–§11.2 |
| Shift tests | H6 leave-one-cell-out; **H6c super-category shift defined by U-MRG-6K** (calibrate on its 5 super-categories, test on the other 10) | §11.4 |
| Primary endpoint (benchmark) | Mean Dice per model on `clean_shared_strict` after rule V (769 items / 344 volumes; package: 774 / 349) vs `full`; "headline vs erratum" rule, which must also hold within cells | §9.2 |
| Failures | Pillar 1: no mask = Dice 0. Pillar 2: no non-empty mask = forced abstention (coverage pays for it) | §6.2 |
| Calibration cells | group6: CT; MRI; XR+MG; ENDO+DERM+FUNDUS+OCT; PATH; US | §2.5, §12 |
| Images | Released grey images for every confirmatory analysis; colour-restored images only in the secondary colour analysis (§9.4) | §2.8 |

The power analysis shows that **the primary guarantee is likely vacuous unless the best signal is strong** (AUROC ≳ 0.85 with a binormal ROC, or ≳ 0.75 if errors rarely reach the top of the score range). The decision tree (§14.1) therefore fixes, before any result, what the paper reports and claims in each outcome.

---

## 1. Questions and estimands

1. **Benchmark (pillar 1).** How do model rankings and gaps on U-MRG-14K change once (a) box/point targets are corrected (affects IoU and pDice only) and (b) items whose volume/patient/video, or exact image, was in a model's training data are removed (affects Dice)? Did MedReasoner learn the scaling bug as a rule, or only reproduce it on volumes it trained on?
2. **Guarantee (pillar 2).** For a new query drawn from the deployment population (a new volume drawn uniformly, then an item drawn uniformly within it), does the certified abstention rule satisfy P(Dice < τ | answered) ≤ α with probability ≥ 1 − δ over the calibration draw, and what fraction of queries does it answer (certified coverage)? If the answer is "almost none", what tolerance *is* certifiable, and what would it take to certify the target tolerance?
3. **Signals, groups and shift (pillar 3).** Which abstention signal yields the largest certified coverage; does pooled calibration hide per-modality violations; does the guarantee transfer across modalities and across finding/anatomy super-categories; is the segmenter's own predicted IoU informative only when the segmenter is frozen?

The guarantee is for the **greedy (sample 0) mask** of the deployed model. Sampled chains are used only to compute uncertainty signals.

---

## 2. Data

### 2.1 Source
- U-MRG-14K, Hugging Face `zzzyzh/U_MRG_14k`, revision `c09466bec193fc4600d1cfacde3e15918ba7e2a4`, test split only (2,480 items; two parquet shards, sha256 `a57d5dda…328cf` and `e7591a9d…9635a`). The train split is used only for contamination flags.
- All test images and masks are 840 × 840. All masks are binary {0, 255} and non-empty. All test IDs are unique.
- **The parquet stores only the question.** `prompt[0].content` equals `extra_info.problem` (`items.jsonl` field `query`) for all 2,480 items. No model's instruction template is stored; each adapter applies its model's own template (§4).
- `benchmark/items.jsonl` is the single per-item table used by every analysis (targets, flags, cells), with the rule-V overrides of §2.3 applied on top.
- **Licence.** U-MRG-14K carries no licence; its content derives from CC BY-NC-SA 4.0 sources (SA-Med2D-20M, BiomedParseData) and IMIS-Bench. `items.jsonl` redistributes item IDs, the **question text** and the released and corrected target coordinates, plus derived flags; it contains no images or masks. It is released under CC BY-NC-SA 4.0 with attribution to U-MRG-14K / MedReasoner and the source datasets (`benchmark/README.md` §7).

### 2.2 Target correction
- 647 items (26.1%) have released box/point targets multiplied by (1024/W, 1024/H) of the source size (IMIS-Bench naming, EndoVis `seq_*`, PH2 `IMD*`, one SICAPv2 tile). Masks are correct.
- **Corrected targets are `items.jsonl` `gt_box` / `gt_points`**: released ÷ the exact rule factor `scale_factor`, per axis, rounded half-up to the integer pixel grid (the release's own convention, inclusive box maxima). Items that are not mis-scaled keep their released targets unchanged, so IoU and pDice change **only** on the 647 mis-scaled items.
- Verification (`benchmark/build_log.txt`): corrected box IoU against the mask's tight box ≥ 0.926 (median 0.997), every corner within 1 px; **1,294/1,294 corrected points lie on the mask; 0 exceptions**.
- `gt_box_from_mask` (the mask's inclusive tight box) is used **only** for the MedSAM2 oracle prompt (§4.5) and for the authors'-targets check (§14.2 rule 5). It equals `gt_box` on 554/2,480 items and differs by at most 2 px per corner elsewhere.
- The scorer must reproduce `items.jsonl`'s `mis_scaled` column against the flags CSV exactly (unit test) before any scoring.

### 2.3 Volume groups and rule V (video-level grouping of 2-D colonoscopy sources)
- `volume_group` from the audit (987 groups on the full test set; median 2 items per group, maximum 38). Every group belongs to exactly one modality and one group6 cell (checked by `cell_counts.py`).
- **Rule V.** The audit treats every 2-D image as its own group. That is wrong for sources whose images are consecutive video frames:
  - **CVC-ClinicDB**: U-MRG train holds 100 CVC-ClinicDB frames, and every one of the 20 test frames lies 1–8 frame indices from a training frame (`video_sources.md`). The release encodes no video ID, so all 20 test frames form one group `CVC-ClinicDB|all`, flagged `umrg_train_same_volume = 1` and `mecovqa_same_volume = 1`.
  - **PolypGen**: where the ID carries a video key (7 items), items are grouped by video; 2 become U-MRG-train-exposed.
  - **Kvasir-SEG, NeoPolyp** (and PolypGen items without a key): opaque per-image IDs; image-level groups are kept. Sensitivity analysis **S-video** drops them from every clean subset.
  - Implemented in `docs/power/video_sources.py` → `video_source_overrides.csv` (27 rows). Clean flags are recomputed from the exposure flags with the audit's definitions.
- **Effect:** U-MRG-train exposure 737 → 759 items (30.6%); MeCoVQA same-volume 926 → 931; group count 987 → 968; `clean_MedReasoner` loses 22 items (CVC 20, PolypGen 2), `clean_MedPLIB` and `clean_shared_strict` lose the 5 CVC items they contained.
- **All analyses in this plan use the rule-V groups and flags.** The benchmark package's flags (`items.jsonl`, audit grouping) are reported in the audit table for continuity, and the analysis code applies `video_source_overrides.csv` on top of `items.jsonl` (unit test: reproduces `docs/power/outputs/cell_counts.csv` exactly).

### 2.4 Evaluation subsets

| Subset | Definition | Package flags (items / groups) | **Rule V (used)** | n_cal (rule V) |
|---|---|---|---|---|
| `full` | all test items | 2,480 / 987 | **2,480 / 968** | 483 |
| `MedReasoner_trainvol_removed` | `umrg_train_same_volume == 0` | 1,743 / 751 | **1,721 / 729** | 363 |
| **`clean_MedReasoner`** (primary for pillar 2) | U-MRG-train volumes and Lingshu source datasets removed | 1,447 / 623 | **1,425 / 601** | **299** |
| `clean_MedPLIB` | MeCoVQA same-volume removed | 1,554 / 679 | **1,549 / 674** | 335 |
| `clean_BiomedParse` | unverifiable BiomedParse split removed | 2,278 / 880 | **2,278 / 861** | 429 |
| LISA | all items (no medical training data) | 2,480 / 987 | 2,480 / 968 | — |
| **`clean_shared_strict`** (primary for pillar 1 rankings) | clean for MedReasoner, MedPLIB, BiomedParse and UniBiomed | 774 / 349 | **769 / 344** | 170 |
| `mis_scaled` | `mis_scaled == 1` (H1) | 647 / 187 | 647 / 168 | — |
| S-video variants | additionally drop Kvasir-SEG, NeoPolyp, PolypGen | — | clean_MedReasoner 1,362 / 544; shared strict 746 / 322 | 271; 159 |

Citrus-V has no definable clean subset (§3.2).

### 2.5 Calibration cells (group6)
CT; MRI; XR+MG (X-ray + digital mammography); ENDO+DERM+FUNDUS+OCT; PATH; US. Calibration sizes under §10.2 (one item per calibration volume, `floor(groups/2)` per cell; `docs/power/outputs/cell_counts.md`, rule V):

| Subset | CT | MRI | XR+MG | ENDO+DERM+FUNDUS+OCT | PATH | US | Pooled |
|---|---|---|---|---|---|---|---|
| full | 134 | 110 | 87 | 88 | 20 | 44 | 483 |
| clean_MedReasoner | 69 | 70 | 47 | 81 | 10 | 22 | **299** |
| clean_MedPLIB | 64 | 68 | 70 | 78 | 20 | 35 | 335 |
| clean_shared_strict | 31 | 43 | 20 | 44 | 10 | 22 | 170 |

Minimum answered calibration count with zero errors, m0 = ⌈ln δ / ln(1 − α)⌉: 11 at (0.20, 0.10), 14 at (0.20, 0.05), 22 at (0.10, 0.10), 29 at (0.10, 0.05).

### 2.6 U-MRG-6K super-category partition (for H6c)
- U-MRG-6K (`zzzyzh/U_MRG_6k` @ `d131579b`) **adds no data**: its 1,297 test items are exactly the U-MRG-14K test items in five super-categories {abdomen anatomies, neoplasm, non-neoplasm, lung, brain anatomies}, and its train split is a subset of U-MRG-14K train (`docs/checks/umrg6k.md`). No 6K item enters any calibration pool.
- It defines an **externally chosen partition** of the 14K test set: the "6K half" (those five super-categories, `umrg6k_role == "test"`) and the "complement" (the other ten: heart, infection, histology structure, surgical instrument, vessel, eye, skeletal, fluid abnormality, oral, neck; `ood_test_derived`). Our frozen models were trained on all super-categories, so this is a calibration-transfer shift, not the paper's Table 6 generalisation test.
- **Group independence:** the two halves share 44 volume groups on the full test set (35 within `clean_MedReasoner`, 14 within `clean_shared_strict`). These groups are **dropped** from both halves.
- Sizes (items / groups, shared groups dropped). The check's sizes (audit grouping) and the rule-V sizes used here:

| Population | Check (audit grouping): 6K half → complement | **Rule V (used)** |
|---|---|---|
| `full` | 1,060 / 606 → 1,088 / 337 | 1,060 / 587 → 1,088 / 337 |
| `clean_MedReasoner` | 593 → 571 items | **571 / 343 → 571 / 223** |
| `clean_shared_strict` | 277 / 193 → 381 / 142 | 272 / 188 → 381 / 142 |
| `clean_MedReasoner`, MRI only | — | 128 / 64 → 221 / 61 |

- Per cell (`clean_MedReasoner`, rule V, 6K half → complement): CT 243/121 → 51/10; MRI 128/64 → 221/61; XR+MG 79/44 → 59/38; ENDO+DERM+FUNDUS+OCT 114/108 → 101/55; PATH 0 → 59/20; US 7/6 → 80/39. The partition is confounded with modality: pathology, fundus and OCT occur only in the complement; dermoscopy and mammography only in the 6K half.

### 2.7 Colour-restorable items (secondary colour analysis, §9.4)
- 496 test items are in colour modalities (endoscopy 195, pathology 166, fundus 84, dermoscopy 51); U-MRG stores them grey (R = G = B).
- **Restorable without login: 351 items** (176 groups, rule V), via three routes (`docs/checks/colour_restoration.md`): U-MRG-6K's R↔B-swapped colour images (136: PolypGen 22, Kvasir-SEG 22, NeoPolyp 21, CVC-ClinicDB 20, ISIC 20, PH2 20, UWaterloo 11); the UniBiomed BiomedParse-format mirror (214: DRIVE 9, REFUGE 40, GlaS 59, PanNuke 106); Mendeley SICAPv2 (1 tile).
- **Excluded:** EndoVis `seq_*` (110 items; no identified source release; all in U-MRG-train videos) and G1020 (35; gated BiomedParseData; §9.4).
- Restorable items per subset (rule V; audit grouping in brackets): `clean_shared_strict` **162 / 98** (167 / 103); `clean_MedReasoner` 222 (244); `clean_MedPLIB` 311 (316); `clean_BiomedParse` 309 (309).

### 2.8 Image variant
Every confirmatory analysis uses the **released grey images** (`meta.json` `image_variant = "released-grey"`). Colour-restored images (`"colour-restored"`) appear only in §9.4.

---

## 3. Models and roles

### 3.1 Roster

| Model (weights) | Role | Pillars | Runs |
|---|---|---|---|
| **MedReasoner-Soft-7B** (`zzzyzh/MedReasoner-Soft-7B`) + MedSAM2 (`wanglab/MedSAM2` `MedSAM2_latest.pt` @ `e4a6f35e`, config as in MedReasoner's `sam_zoo`) | **Primary subject**: decoupled RL reasoner + frozen segmenter; the only model trained on U-MRG train | 1, 2, 3 | greedy + K = 8 sampled chains, full test |
| MedReasoner-Hard-7B | Variant (same pipeline, other reward) | 1 (ranking), 3 (replication, if budget) | greedy; K = 8 optional |
| MedPLIB-7b-2e (`Huangxs/MedPLIB-7b-2e`, bf16, SAM-Med2D decoder) | End-to-end `<SEG>` medical MLLM | 1, 3 (H7) | greedy, full test |
| LISA-7B-v1 (`xinlai/LISA-7B-v1`, SAM ViT-H) | General-domain reasoning segmentation; uncontaminated by construction | 1, 3 (H7) | greedy, full test |
| Citrus-V-8B (`jdh-algo/Citrus-V-8B-v1.0`) | Conditional (§3.2) | 1, 3 (H7) only if included | greedy |
| MedSAM2 + `gt_box_from_mask` | **Oracle upper bound** for the segmenter given a perfect box; not ranked | 1 (reference), 3 (H7 reference) | deterministic |
| BiomedParse v1 + oracle category text | Text-prompted specialist told the answer; **reported only on its vocabulary-covered subset**; not ranked | 1 (reference) | deterministic |

Every weight file, config and code checkout is recorded by hash/commit in `meta.json` (schema). All models run in bf16 without quantization on a ≥ 40 GB card.

**24 GB fallback** (amendment required): MedReasoner (vLLM, `--gpu-memory-utilization 0.90 --max-model-len 4096`) and MedSAM2 fit. MedPLIB in bf16 (about 26 GB peak) does not, so it runs with `--load-8bit` and its rows are labelled "MedPLIB (8-bit)". The bf16-vs-8-bit agreement check (Dice between the two masks; mean and 5th percentile) is run on 200 group6-stratified items in bf16 **with CPU offload** of the language-model layers (GPU memory capped at 22 GiB). If offloaded bf16 cannot run, the check is reported as not done.

### 3.2 Inclusion rules fixed now
- **Citrus-V.** Included in confirmatory analyses **only if, before the first GPU inference run of this project, both** of the following hold, so that a `clean_CitrusV` flag can be computed at `volume_group` level:
  1. the public MeCoVQA-G+ release (`jdh-algo/MeCoVQA-G-Plus`) has been matched against the U-MRG test set at volume level (the same procedure as the audit's MeCoVQA match), and
  2. the CT pseudo-label sources used in Citrus-V's segmentation training are named at a granularity that maps to volumes.

  Condition 2 is currently unmet, so Citrus-V is **excluded** from H2, H4–H7 and every ranking unless it is met in time. If excluded but run anyway, its full-test Dice may appear in a supplementary row labelled "contamination unknown". The MeCoVQA-G+ match itself (condition 1) is still run before the first GPU run and its overlap reported, because it also documents Citrus-V's exposure.
- **BiomedParse vocabulary map.** Built before inference from U-MRG `category` names and BiomedParse's `target_dist.json` only (exact match, then a hand-written synonym list). Each mapped item also gets the BiomedParse modality-site key needed for its p-value. Items without a mapping are out of the BiomedParse subset. The map (`inference/biomedparse_oracle/category_map.csv`) is hashed in the manifest and never edited afterwards.
- **No other models** (Seg-Zero, UniBiomed, MediSee, IBISAgent, PathChat-SegR1, …) enter confirmatory analyses. Seg-Zero-7B may be added as a supplementary MedReasoner-paradigm baseline via amendment.

---

## 4. Inputs, prompts and output parsing

All models receive the released 840 × 840 RGB (grey) PNG unchanged, through each model's own preprocessing. `{question}` is `items.jsonl` `query` (= parquet `prompt[0]["content"]`), verbatim except for stripping leading/trailing whitespace. The sha256 of each literal template string below is in the manifest; the sha256 of each adapter's `build_prompt()` output over all 2,480 items is appended to the manifest before the first GPU run (§8.1).

### 4.1 MedReasoner-Soft / Hard (reasoning prompt, released evaluation template)
Chat messages: system `"You are a helpful assistant."`; user = [image as `image_url` (base64 PNG), text]. The text is the `think=True` template from `eval/vllm_eval.py` (`prepare_message`, commit `920fc2c`), extracted by parsing the file (sha256 of the template string with placeholders: `829e9e810c4f82e20f9c250e105d898c6781be8c6f35b9192ae18124207dcb39`, 3,009 characters). `{Question}` is replaced by the question and `{Answer}` by the literal string `{'bbox': [xmin, ymin, xmax, ymax], 'points_1': [x1, y1], 'points_2': [x2, y2]}`. The literal `<image>` line at the top of the template is kept, as in the released evaluation.

```text
<image>
This is a medical image localization task. Modalities include X-ray, CT, MRI, ultrasound, endoscopy, fundus, pathology, dermoscopy, and mammography.
The question provides only implicit cues about the target region. Begin by inferring its likely focus as a clinician would.
Your goal is to use rigorous visual reasoning to identify the anatomical or pathological region implied by the question and precisely locate it in the image.

Think step by step to answer the question and accurately ground the target in the image.
Question: {Question}

Step-by-step guidelines:
1. Interpreting the vague question: The question may not explicitly describe the target. Start by hypothesizing its implied intent using prior clinical knowledge and general context.
2. Gathering visual evidence: Systematically inspect the image and extract relevant visual features—such as shape, edge definition, brightness or density, symmetry, texture, and structural heterogeneity—to validate or revise your initial hypothesis.
3. Inferring the most likely target region: Integrate your clinical hypothesis with visual observations. Narrow down to a single region that best matches the implied intent of the question, guided by the most salient visual cues.
4. Delivering precise localization: Express your conclusion by providing only spatial location details (bounding box and points). Omit diagnosis or classification.
5. Resolving inconsistencies: If earlier reasoning conflicts with visible evidence, revise your interpretation and prioritize the observed visual data.

Output Formats:
Your response must adhere to a strict format, containing exactly one <think> block followed immediately by one <answer> block:
- <think>...</think>: Use clinical reasoning to precisely explain how the observed visual features and relevant medical context were integrated to determine the target region in the image.
- <answer>...</answer>: This section must contain a JSON object with the following keys and values:
    "bbox": the tightest bounding box enclosing the target region.
    "points_1": a primary key point within the bbox, on the target region.
    "points_2": a second, distinct key point within the target region.

Response Rules:
- The entire output must be a single continuous string, containing precisely one <think> block and one <answer> block, with no additional text or formatting.
- The <think> section must exclusively reflect confident clinical reasoning focused on precise localization, without any hedging, ambiguity, or expressions of uncertainty.
- The <answer> block must not be empty. You must always output a valid bounding box and two key points.
- The bounding box must be the tightest possible rectangle that completely encloses the target region, excluding any background pixels.
- The two key points must have distinct coordinates, lie strictly within the target region, and correspond to different salient visual cues.

Example Output:
<think> thinking process here </think><answer>{Answer}</answer>
```

**Parsing** (as `eval/utils.py::extract_think_bbox_points`): regex `<answer>\s*({.*?})\s*</answer>` (DOTALL), single quotes → double quotes, JSON decode; require `bbox` with 4 numbers and `points_1`, `points_2` with 2 numbers each. Anything else is a parse failure. Coordinates are absolute pixels in the 840 frame and are **not clipped** (primary, matches the released pipeline); a clipped variant is a sensitivity analysis. The raw box is kept as `x_pred_box_raw` when x1 > x2 or y1 > y2 (upstream scores the raw box; an inverted box has IoU 0).

**Segmenter step** (as `eval/statistic.py`): `SAM2ImagePredictor.set_image(RGB array)`; three calls — points only, box only, box + points (joint) — each with point labels [1, 1], default `multimask_output=True`, keep the mask with the highest predicted IoU. **The joint mask is the model's answer** (the configuration behind the paper's 37.78 Dice). The box-only and points-only masks are kept for the prompt-agreement signal and the reproduction gate.

### 4.2 MedPLIB-7b-2e
MeCoVQA-G-format record, one per item; the human turn is exactly (adapter template `mecovqa`, `inference/lisa/segtoken.py` `PROMPT_TEMPLATES`):
```text
<image>
{question} Please generate a mask that segments the answer to this question in this image.
```
This is MeCoVQA-G's own grounding template "Please generate a mask that segments the {target} in this image." (19,947 of the 100,482 MeCoVQA-G train records use the "Please generate a mask that segments the " phrasing and 20,051 the "Please segmenting the " variant; "Please segment the " never occurs), with the target replaced by a reference to the answer of the implicit question, so the target is never named. Conversation template, image preprocessing and decoding are those of `model/eval/vqa_infer.py --eval_seg` at commit `5ab54bc`, unchanged except for logging hooks (router logits, `<SEG>` emission, `iou_predictions`).
- **Mask:** SAM-Med2D logits upsampled to 840 × 840 by the model's own post-processing, **sigmoid > 0.1** (upstream `vqa_infer.py` L565). Sigmoid > 0.5 (saved by the adapter as `masks_alt_t0.5/`) is a sensitivity analysis.
- **No `<SEG>`:** upstream silently decodes the hidden state at position −2. The adapter keeps that fallback mask (as upstream scores it) and flags `seg_emitted = false`, `x_seg_fallback = true`. **Primary:** the fallback mask is scored, as upstream does. **Sensitivity:** fallback items are treated as "no mask" (Dice 0). The fallback rate is reported.

### 4.3 LISA-7B-v1
`chat.py` logic at commit `3cb2d43`: conversation template `llava_v1`, `use_mm_start_end=True`, CLIP 224 + SAM 1024 (`ResizeLongestSide`), bf16. User text, LISA's ReasonSeg evaluation template for sentence queries (`utils/dataset.py` `ValDataset` L394-399), **including the space after the newline**:
```text
<image>
 {question} Please output segmentation mask.
```
Mask = `pred_masks > 0` (sigmoid > 0.5). No `[SEG]` → no mask. Several `[SEG]` → the first.

### 4.4 Citrus-V-8B (only if included, §3.2)
`projects/inference.py` (ms-swift `PtEngine`), user text identical to MedPLIB's (§4.2). Masks returned as RLE at native resolution, resized to 840 × 840 nearest-neighbour.

### 4.5 MedSAM2 oracle
Same predictor and checkpoint as §4.1. Prompt = `gt_box_from_mask` only, `multimask_output=True`, keep the highest predicted IoU. Secondary oracles: the corrected target box `gt_box`; `gt_box` + the two corrected points.

### 4.6 BiomedParse v1 oracle
`interactive_infer_image(model, image, prompts=[target_name])` with `target_name` from the frozen map (§3.2); mask = probability > 0.5; p-value from `check_mask_stats(image, mask*255, modality_site_key, target_name)`.

### 4.7 Prompt robustness (secondary, exploratory)
On a stratified 300-item subset of `clean_shared_strict` (50 per group6 cell, or all of a smaller cell, seed 20261104), MedPLIB and LISA are rerun with each other's template (`reasonseg` / `mecovqa`), and MedPLIB with the explicit-category prompt in MeCoVQA-G's own phrasing:
```text
<image>
Please generate a mask that segments the {category} in this image.
```
where `{category}` is `items.jsonl` `category` with `_` replaced by a space. Reported as sensitivity; never used for rankings.

---

## 5. Decoding, sampling and seeds

| Model | Sample 0 (answer) | Samples 1..K (signals only) |
|---|---|---|
| MedReasoner Soft/Hard (vLLM 0.8.5, transformers 4.52.4) | greedy: `temperature=0`, `repetition_penalty=1.05`, `max_tokens=2048`, `logprobs=true`, `top_logprobs=20` | `n=8`, `temperature=1.0`, `top_p=1.0`, `top_k=-1`, `repetition_penalty=1.05`, `max_tokens=2048`, `logprobs=true`, `top_logprobs=20`, `seed=item_seed` |
| MedPLIB, LISA, Citrus-V | native greedy (`do_sample=False`) | not run in the confirmatory plan |
| MedSAM2 oracle, BiomedParse | deterministic | — |

- **The `generation_config` trap.** The released MedReasoner `generation_config.json` sets `top_k=1, top_p=0.001, temperature=0.1`, and vLLM 0.8.5 applies it by default (`--generation-config auto`). The server is therefore launched with `--generation-config vllm`, and every request sets all sampling fields explicitly. Gate: on the first 20 items, at least 15 must have ≥ 2 distinct answer strings among the 8 samples; otherwise stop and fix the configuration. Once the configuration is verified, low diversity is a finding, not a bug.
- Repetition penalty 1.05 matches the paper's stated generation setting; T = 1.0 with no truncation makes sample agreement a property of the model's own predictive distribution, with nothing tuned on results.
- vLLM V1 log-probs come from raw logits (before temperature and penalties); token entropies are estimated from the top-20 with the adapter's `"lower"` estimator (the least-entropy completion of the unobserved tail; never above the true entropy) and are labelled "top-20 lower-bound" in the paper.
- **Seeds.** `item_seed = int(sha256(item_id)[:8], 16)`. Analysis seeds: split r uses `numpy.random.default_rng(20261104 + r)`, r = 0..199; bootstraps use `default_rng(20261104 + 10_000 + b)`.
- **K fallback.** If measured mean chain length on the first 50 items exceeds 1,000 tokens and the projected K = 8 cost exceeds 12 GPU-hours, K drops to 4 (amendment), and nothing else changes.

---

## 6. Prediction cache, failures and exclusions

### 6.1 Cache
Every run writes `runs/<model>/<run_id>/` exactly as in `schema/predictions.md`. MedReasoner records, besides the schema keys: `x_n_tokens`, `x_pred_box_raw`, `x_seg_pred_iou_{box,points}`, `x_seg_object_score_logit[_{box,points}]`, and the box-only / points-only masks (`x_mask_box_path`, `x_mask_points_path`). Masks are 840 × 840 single-channel PNG {0, 255}.

**Required before the GPU run (§8.1):**
- **Per-token coordinate data for PACE.** For every chain, for each token carrying a coordinate digit inside the `<answer>` brackets: the token string, its top-20 log-probs, and its `"lower"` entropy, in output order (e.g. an aux `.npz` referenced by `x_coord_tokens_path`). The current adapter computes `coord_token_entropy` online but does not store these; without them S_pace cannot be computed.
- **MedSAM2 logits for SDC (one of):** (a) the low-resolution mask logits of the kept joint-prompt mask of sample 0, saved as an aux `.npy` (`x_mask_logits_path`); or (b) a deterministic MedSAM2 re-run from the cached greedy box and points (same checkpoint, image and call), accepted only if its hard mask agrees with the cached mask at Dice ≥ 0.999 on ≥ 99% of items. If neither is available, S_sdc is reported as unavailable (it is not in the H4 family).

### 6.2 Failure handling (decided now)
- **Pillar 1 (benchmark metrics):** an item with no mask (parse failure, no `[SEG]` for LISA, runtime error after one retry) or an empty mask scores **Dice 0, IoU 0, pDice 0**. This matches MedReasoner's `statistic.py`, which keeps failed items in the mean as 0. The failure rate per model and cell is reported. MedPLIB's no-`<SEG>` fallback is handled as in §4.2.
- **Pillar 2 (guarantee):** the deployed rule answers only if the greedy output yields a **non-empty mask** and the signal is ≥ λ. An item without a non-empty mask is a **forced abstention**. This is a label-free selection rule, so LTT validity is unaffected, and coverage is computed over all items, so forced abstentions cost coverage. Sensitivity: the "always answer" convention, where such items count as answered with Dice 0.
- **Sampled chains:** an unparseable chain contributes an empty mask; Dice(∅, ·) = 0 in agreement signals, so failures lower agreement.
- **Infrastructure errors** (OOM, timeout): rerun once; persistent failures are treated as above and listed by ID.

### 6.3 Exclusions
- No test item is excluded from `full`.
- BiomedParse is evaluated only on mapped items (§3.2). Citrus-V per §3.2.
- Nothing is excluded after seeing outputs. An item with a data defect discovered later (corrupt image, etc.) is reported, kept in the primary analysis, and dropped only in a labelled sensitivity analysis.

---

## 7. Metrics

All metrics are computed by `benchmark/score.py`, which replicates MedReasoner's `eval/` code at commit `920fc2cf` (file and line citations in `benchmark/README.md` §6).
- **Dice** (primary quality): `2·|P ∩ G| / (|P| + |G| + 1e-6)` on 840 × 840 binary masks; P empty → 0 (G is never empty). A perfect mask scores just below 1; no analysis uses τ = 1.
- **IoU (box)** against the **corrected** box `gt_box` (`iou_corrected`), using MedReasoner's continuous-coordinate `compute_iou` on the box the model emitted (`x_pred_box_raw` if present). Models without a box use the tight box of their predicted mask (empty → 0).
- **pDice** against the **corrected** points (`pdice_corrected`); only for models that emit two points. Two versions are reported:
  - **upstream pDice**, as MedReasoner's code and RL reward compute it: `2·|A ∩ B| / (|A ∪ B| + 1e-5)` over the two discs, which is **2 × disc IoU** and ranges over **[0, 2]** (a perfect point pair scores about 2.0). This is the version comparable with the paper's tables;
  - **paper-definition pDice** (disc Dice, as the paper's text defines it): `2p / (2 + p)` per item, range [0, 1] (`metrics.disc_dice_from_pdice`).

  The conversion is monotone per item, but means of the two versions can in principle order models differently, so both are shown. No hypothesis test uses pDice.
- **Legacy IoU / pDice** against the released targets (`*_released`), used for the reproduction gate and for H1.
- **Aggregation:** the item-weighted mean × 100 (paper convention) is primary for pillar 1; the volume-weighted mean (each volume weight 1, items 1/n_v) is a sensitivity analysis. Every interval in pillar 1 is a 95% percentile volume-cluster bootstrap (§13).
- **Error indicator** for pillar 2: e = 1{Dice < τ}.

---

## 8. Pre-GPU checklist and reproduction gate

### 8.1 Before the first GPU run
1. Append to `prereg_sha256.txt`: the sha256 of each adapter's `build_prompt()` output over all 2,480 items (one hash per model and template), computed in dry-run mode; check that each matches the template strings of §4.
2. The MedReasoner adapter stores the per-token coordinate data of §6.1 (PACE), and either the MedSAM2 logits or the re-run procedure for SDC is in place.
3. The analysis code applies rule V on top of `items.jsonl` and reproduces `docs/power/outputs/cell_counts.csv` (unit test).
4. The MeCoVQA-G+ match is run and the Citrus-V decision of §3.2 recorded.
5. The `rgcal` certification call of §10.3 reproduces `power_ltt.py`'s fixed-sequence selection on simulated inputs (unit test), and the full `rgcal` test suite passes. The sha256 of every `rgcal/*.py` file is appended to the manifest at code freeze, before any real cache is read.

### 8.2 Reproduction gate (before any other analysis)
MedReasoner greedy outputs scored with the **released** targets and the upstream code paths (upstream pDice) must reproduce the paper within ±1.5 points:

| Quantity | Paper | Accept range |
|---|---|---|
| Soft: IoU / pDice / Dice (joint) | 32.42 / 26.55 / 37.78 | ± 1.5 each |
| Soft: Dice points-only / box-only | 34.86 / 37.15 | ± 1.5 |
| Hard: IoU / pDice / Dice | 31.69 / 24.36 / 33.51 | ± 1.5 each |

- **Soft fails:** stop and investigate (prompt, image encoding, vLLM version, MedSAM2 config/checkpoint). No downstream analysis is run until the gate passes or the discrepancy is explained and recorded as an amendment, in which case our numbers are used and the gap is reported.
- **Soft passes, Hard fails:** the analysis proceeds. Hard stays in the H2 ranked set with our numbers and a flagged discrepancy; an H2 sensitivity analysis excludes Hard. Hard is not used in pillar 3.

---

## 9. Pillar 1: benchmark re-evaluation

### 9.1 H1: did MedReasoner learn the scaling rule?
- **Data:** MedReasoner-Soft greedy predicted boxes (pre-segmenter; `x_pred_box_raw` if present) on the 647 mis-scaled items. For item i and axis a ∈ {x, y}: c_pred = predicted box centre, c_true = centre of the corrected box `gt_box`, f = the rule factor `scale_factor`. Only axes with |ln f| ≥ ln 1.05 enter.
- **Statistic:** r_ia = ln(c_pred,ia / c_true,ia), g_ia = ln f_ia, and the robust slope **β̂ = median over (i, a) of r_ia / g_ia**. β = 1: predictions follow the mis-scaled frame. β = 0: predictions are in the correct frame. 95% CI by volume-cluster bootstrap (B = 2,000). Non-positive centres (unparseable boxes) are dropped and counted.
- **Strata (pre-specified):** most mis-scaled items sit in volumes MedReasoner trained on, where reproducing the mis-scaled target is memorisation rather than a learned rule. β̂ is estimated separately on:
  - **clean stratum**: mis-scaled ∩ `clean_MedReasoner` (rule V: **117 items / 59 groups**: MnM2 33, WORD 32, PH2 20, HCC-TACE 15, CRLM 10, IMIS-US3D 7);
  - **leaked stratum**: mis-scaled ∖ `clean_MedReasoner` (530 / 109);
  - pooled (647 / 168), descriptive.
- **Decision:**
  - **"learned the rule"** if, in the **clean stratum**, β̂ ≥ 0.5 and the CI lower bound > 0.25;
  - **"reproduces training targets only"** if the leaked stratum meets that criterion and the clean stratum does not;
  - **"did not learn"** if the clean-stratum CI upper bound < 0.25;
  - otherwise inconclusive.
- **Secondary:**
  - (i) Fraction of predicted boxes with any coordinate > 840, on mis-scaled vs correctly-scaled items, per stratum (risk difference, cluster-bootstrap CI).
  - (ii) Paired median of IoU(pred, released box) − IoU(pred, corrected box) on the 647 items.
  - (iii) As a control, median r on correctly-scaled items, where it should be ≈ 0.
  - (iv) Dice on mis-scaled vs other items within the same source families (exploratory).
- **Caveat stated in advance:** predictions clipped at the image border attenuate β towards 0, so the test is conservative for "learned".

### 9.2 H2: contamination changes rankings ("headline vs erratum")
- **Ranked set:** MedReasoner-Soft, MedReasoner-Hard, MedPLIB, LISA, plus Citrus-V only if included. The MedSAM2 oracle and BiomedParse are references, not ranked.
- **Metric:** mean Dice (item-weighted) on `full` and on `clean_shared_strict` (rule V: 769 / 344).
- **Statistics:**
  - Kendall τ_b between the full and clean rankings.
  - Every pairwise mean-Dice difference on each subset.
  - lead_S = Dice(MedReasoner-Soft) − max over the non-MedReasoner ranked models of Dice, on subset S (may be negative); Δlead = lead_clean − lead_full.
  - **Within-cell (re-weighted) versions** of all of the above: clean-subset means re-weighted to the full-test group6 item composition (CT 0.324, MRI 0.275, XR+MG 0.141, ENDO+DERM+FUNDUS+OCT 0.140, PATH 0.067, US 0.054). The full-test means are unchanged by this, so the re-weighted contrast compares like cells with like. This matters because the modality composition of `clean_shared_strict` differs sharply from `full` (modality total-variation distance 0.256; CT 0.32 → 0.15, MRI 0.27 → 0.38).
  - All with volume-cluster bootstrap CIs: resample volumes from `full`; recompute both subsets on each resample; B = 2,000.
- **Decision. "Headline"** if (a) or (b) holds **both** for the raw contrast **and** for the within-cell re-weighted contrast (the same pair for (a); the same sign for (b)):
  - **(a) confirmed reversal:** some pair is ordered A > B on `full` with the paired-difference 95% CI excluding 0, and B > A on `clean_shared_strict` with its 95% CI excluding 0;
  - **(b) confirmed gap change:** |Δlead| ≥ max(0.5·|lead_full|, 2.0 Dice points) and the 95% CI of Δlead excludes 0. If MedReasoner-Soft does not lead on `full` (lead_full ≤ 0), (b) is evaluated with the same formula and described as a change in MedReasoner-Soft's gap to the best other model.

  Otherwise **"erratum"**: the benchmark correction becomes a half-page section plus a supplementary table, and the paper leads with pillars 2–3. A change in Kendall τ alone, without (a) or (b), does not count. If (a) or (b) holds on the raw contrast only, it is reported as "explained by composition", not as a headline.
- **Mechanism (descriptive):**
  - Per-model leakage benefit: mean Dice on the model's leaked items − mean Dice on its clean items, standardised within group6 cells (weights = leaked counts per cell).
  - Rankings on IoU/pDice with released vs corrected targets.
- **Sensitivity:** audit grouping (benchmark-package flags, 774 / 349); S-video; the inferred shared clean subset (unverified BiomedParse items treated as test); MedReasoner's own clean subset vs the rest; Hard excluded (§8.2); MedPLIB threshold 0.5 and fallback-as-no-mask (§4.2).

### 9.3 Oracle and specialist references
- MedSAM2-oracle Dice on every subset gives the segmenter ceiling.
- Gap decomposition for MedReasoner: oracle Dice − MedReasoner Dice is the "reasoning/localisation gap", reported per group6 cell.
- BiomedParse is reported on (mapped ∩ `clean_BiomedParse`) only, next to the other models on the same items.

### 9.4 Colour (secondary, descriptive)
Grey images remain primary for everything else (§2.8). The colour analysis asks whether the grey release disadvantages colour-trained models.
- **Items:** primary colour set = restorable ∩ `clean_shared_strict` (rule V: **162 items / 98 groups**; pathology 59, fundus 49, dermoscopy 31, endoscopy 23). Secondary set = all **351** restorable items (each model also on its own clean intersection: MedPLIB 311, BiomedParse 309 ∩ mapped, LISA 351), labelled contamination-unadjusted. **EndoVis (110) is excluded** (no source). G1020 (35) enters the secondary set only if the BiomedParseData gate is accepted before the colour runs, with the same per-item check.
- **Routes:** U-MRG-6K colour with R and B swapped back (136 items), the UniBiomed BiomedParse-format mirror (214), Mendeley SICAPv2 (1). The restoration script and per-item manifest live in the benchmark package; restored images are never redistributed.
- **Per-item acceptance (exact conditions):** re-derive the U-MRG grey image from the restored colour image with the recovered pipeline (colour at 1024², truncating ITU-R 601 luma `(9797R + 19234G + 3737B) >> 15`, float bicubic resize to 840 with a = −0.75, no antialiasing) and compare with the released grey image. Accept if **≥ 99.9% of pixels are identical and max |Δ| ≤ 1**. For the U-MRG-6K route and Kvasir-SEG, where only the 840 colour image exists, accept if the ITU-R 601 luma of the 840 colour image has **MAE ≤ 1.0 grey level** against the released grey image (observed maximum 0.52). Failing items are excluded and listed. Masks and geometry are unchanged; no luma-locked variant is used.
- **Models:** MedPLIB, LISA, BiomedParse (mapped items), Citrus-V only if included. MedReasoner-Soft greedy (trained on grey) is run as a negative control if budget allows. No sampled chains.
- **Statistic:** per model, paired mean Dice difference (colour − grey) × 100 with a 95% volume-cluster bootstrap CI (B = 2,000), on each item set; also the model ranking on the 162-item set in each variant. Descriptive only: no hypothesis test, not part of H2, never used for rankings.

---

## 10. Pillar 2: the selective guarantee

### 10.1 Statement
For the deployed rule g_λ(x) = 1{non-empty greedy mask, S(x) ≥ λ}:

  P_cal( R(λ̂) ≤ α ) ≥ 1 − δ, where R(λ) = P( Dice < τ | g_λ = 1 ),

and probability is over the calibration draw. The test point is a new volume drawn uniformly from the population of volumes, then an item drawn uniformly within it. The assumption is exchangeability of volumes between calibration and deployment. **No assumption is made about items within a volume, and none about the shape of R(λ).**

### 10.2 Unit and splits
- **Split:** volumes are split 50/50 into calibration and deployment halves, stratified by group6 cell (`floor(G_c/2)` calibration volumes per cell), R = 200 times (seeds §5). Sensitivity: an unstratified random 50/50 split.
- **Calibration:** one item drawn uniformly per calibration volume (seeded). The other items of calibration volumes are not used anywhere in that split.
- **Deployment half:** all items of deployment volumes, item weight 1/n_v.
  - Realised coverage = Σ w·a / Σ w.
  - Realised selective risk = Σ w·a·e / Σ w·a.
- **Primary population:** `clean_MedReasoner` (rule V, n_cal = 299). Secondary population: `MedReasoner_trainvol_removed` (363). `full` (483) is the leaky sensitivity analysis of §10.11.
- **Why the stratified draw is fine.** The exact-validity argument covers i.i.d. volume draws. The fixed-count stratified draw is checked by simulation (`validity_summary.md` Table J): across homogeneous, heterogeneous and adversarial cell configurations its true violation rate is ≤ 0.059 at δ = 0.10 (z ≤ −8.6 against δ), never above the i.i.d. draw's by more than Monte Carlo error.

### 10.3 Certification procedure (exact)
1. **Grid:** for c_j = j/100, j = 1..100, λ_j = the volume-weighted (1 − c_j) quantile of the deployment half's scores. These are label-free and independent of the calibration data, so the grid is fixed relative to calibration. Items without a non-empty mask have score −∞ and are never answered: any λ_j that would be −∞ is replaced by the smallest finite deployment score, so λ_100 answers every deployment item with a mask. Duplicate thresholds (ties) are collapsed to their first occurrence.
2. **Start:** j0 = the first j with c_j · n_cal ≥ 1.5 · m0(α, δ). j0 depends only on n_cal, α and δ. At the primary, 1.5·m0 = 16.5 and j0 = 6 (c = 0.06). The multiplier 1.5 was chosen by `power_summary.md` Table D: it maximised mean certified coverage among {1, 1.5, 2, 3} and beat Bonferroni over 10 points (0.059 vs 0.032 averaged over the design scenarios).
3. **Hypotheses:** for each j ≥ j0, H_j: R(λ_j) > α. n_j = number of calibration items with g = 1; k_j = errors among them. **p_j = BinomCDF(k_j; n_j, α)**, and p_j = 1 if n_j = 0. Valid conditionally on n_j: given n_j, the answered calibration items are i.i.d. draws from the answered population.
4. **Fixed-sequence testing** at level δ: test j0, j0 + 1, … until the first p_j > δ; λ̂ = λ of the last rejection; if H_{j0} is not rejected, λ̂ = +∞ (abstain on everything). FWER ≤ δ holds for any fixed ordering, so **no monotonicity of R(λ) is assumed**.
5. **Implementation:** `rgcal.calibrate(scores, losses, alpha, delta, clusters=volume_group, mode="one_per_cluster", grid=[λ_{j0}, …, λ_100], start="top", procedure="fixed_sequence", min_accept=1)`, which passes the last four arguments to `rgcal.ltt_certify`. `rgcal`'s defaults (data-dependent grid of calibration scores, `start="first_testable"`, and `analyze()`'s `min_accept_frac = 0.1`) are **not** the primary.
6. **Report** λ̂, realised coverage and realised selective risk on the deployment half.

**Sensitivity (pre-specified): the `rgcal` default.** Data-dependent grid (distinct calibration scores), `start="first_testable"`, **`min_accept = ⌈0.10 · n_cal⌉` (30 at n_cal = 299)**, fixed before results. Its exact validity rests on the **monotone selective-risk assumption** (R(λ) non-increasing as the rule becomes more selective, e.g. P(error | score) non-increasing in the score), which is stated wherever its numbers appear. It is reported next to the primary, never instead of it.

The simulation (`power_ltt.py`) implements exactly the primary procedure. Over 50,400 configurations its true violation rate never exceeded δ by more than 0.58 Monte Carlo standard errors, and averaged 0.39·δ where coverage was non-trivial (`power_summary.md` Table F).

### 10.4 Why not other procedures
- SafeGround-style sup{λ: UCB(λ) ≤ α} scans thresholds without multiplicity control.
- CRC controls the joint risk P(answer ∧ error) in expectation, not the conditional selective risk with high probability (it is reported as a guarantee with different semantics, §10.10).
- Bonferroni was less powerful in our simulation (Table D).
- The same fixed-sequence Clopper–Pearson recipe has been used for LLM QA (CIC); the statistics are not a contribution of this paper.

SCRC and e-value methods (SCoRE) are cited as alternatives, not run.

### 10.5 Choice of (τ, α, δ) and power analysis
**τ = 0.5 (fixed by clinical meaning, not by power).**
- Dice ≥ 0.5 means the predicted and true masks overlap by at least half their mean size.
- Below it, the answer has found the wrong structure or misplaced it badly. That is the failure U-MRG's implicit-query grounding task is about.
- τ = 0.5 sits well below typical inter-rater Dice for organs, so it does not demand contour precision.
- τ ∈ {0.1, 0.3, 0.7} are secondary (§10.8, §10.8a).

**Planning base rate.** No per-item Dice distribution is public. Distributions with the reported mean Dice of 0.378 imply P(Dice < 0.5):
- 0.50–0.59 for a miss/hit mixture (the planning family, because reasoning failures are mostly wrong-target);
- 0.64–0.71 for a unimodal Beta.

Planning p0 = 0.55. Pessimistic p0 = 0.65: clean items, if leakage inflated the reported mean to about 0.30–0.34 (`tau_to_base_error.md`).

**Planning signal strength.** AUROC 0.80 for the best signal (sample-agreement scores in CounterVHD and Zenk et al. are the closest evidence). Three ROC shapes are simulated: binormal (neutral); "confidently wrong" errors, a fraction u of errors scored like correct items (pessimistic: unanimous wrong chains; u = 0.15 in the grid, u ∈ {0, 0.05, 0.10, 0.15, 0.20} in Table H); light-tailed errors (optimistic).

**Pre-registered selection rule** (coded in `power_ltt.py`, output `primary_selection.md`):
- δ = 0.10, the LTT/RCPS convention.
- α = the smallest value in {0.05, 0.10, 0.15, 0.20} for which, under the planning scenario (p0 0.55, AUROC 0.80, binormal, n_cal 299), E[certified coverage] ≥ 0.15 and P[coverage > 0] ≥ 0.90.
- If none qualifies, α = 0.20, the largest value we accept as clinically meaningful, and the primary is flagged at risk of vacuity.

Values above 0.20 would allow more than one poor mask in five answered queries, which we do not call "reliable". The base system fails about 55% of the time, so 0.20 is still a ≥ 2.7-fold reduction.

**Outcome of the rule:** no α ≤ 0.20 qualified (at α = 0.20: E[cov] = 0.048, P[cov > 0] = 0.38; the infinite-n oracle coverage is 0.24). **Primary (τ, α, δ) = (0.5, 0.20, 0.10), flagged at risk of vacuity.**

Expected certified coverage at the primary, pooled `clean_MedReasoner` (n_cal = 299). Cells show mean certified coverage (P[coverage > 0]) (`power_summary.md` Tables A1, B):

| p0 | ROC shape | AUROC 0.70 | 0.75 | 0.80 | 0.85 | 0.90 |
|---|---|---|---|---|---|---|
| 0.55 | binormal | 0.00 (0.04) | 0.02 (0.19) | **0.05 (0.38)** | 0.14 (0.67) | 0.30 (0.87) |
| 0.55 | confidently wrong (u = 0.15) | 0.00 (0.03) | 0.00 (0.06) | 0.01 (0.07) | 0.01 (0.09) | 0.02 (0.12) |
| 0.55 | light-tailed errors | 0.13 (0.86) | 0.19 (0.92) | 0.27 (0.96) | 0.33 (0.97) | 0.40 (0.98) |
| 0.65 | binormal | 0.00 (0.00) | 0.00 (0.05) | 0.01 (0.17) | 0.05 (0.45) | 0.15 (0.76) |
| 0.50 | binormal | 0.01 (0.09) | 0.03 (0.23) | 0.09 (0.52) | 0.21 (0.74) | 0.38 (0.89) |

Other alternatives at the planning point (binormal, AUROC 0.80; Tables A1, A2, C, E):
- **α = 0.10:** 0.00 (0.02). **α = 0.30:** 0.17 (0.64).
- **δ = 0.05 instead of 0.10:** 0.03 (0.25) at AUROC 0.80; 0.27 (0.84) at 0.90.
- **Larger calibration sets help little**, because the base rate and signal quality bind, not n: `full` (n = 483): 0.06 (0.49); `clean_shared_strict` (n = 170): 0.04 (0.23).
- **τ = 0.3 (p0 0.50):** 0.09 (0.52). **τ = 0.7 (p0 0.70):** 0.01 (0.07).

**Confidently-wrong errors** (Table H, α = 0.20, AUROC 0.80 / 0.85 / 0.90): u = 0.05 gives 0.03 / 0.08 / 0.16; u = 0.10 gives 0.02 / 0.03 / 0.07; u = 0.15 gives 0.01 / 0.02 / 0.02.

**What this means.** A non-vacuous primary needs the best signal to reach AUROC ≈ 0.85–0.90 with a binormal-like ROC, or to keep errors out of the top of the score range. Once about 10% of errors are confidently wrong, certified coverage stays ≤ 0.07 even at AUROC 0.90. This is exactly what H4 and the "unanimously wrong" analysis (§11.6) measure, and why the decision tree (§14.1) is fixed now.

### 10.6 Primary endpoint (pillar 2)
**C̄ = mean certified coverage of MedReasoner-Soft with S_agree at (0.5, 0.20, 0.10) on `clean_MedReasoner`, pooled calibration, over R = 200 splits** (realised deployment-half coverage at λ̂; 0 when λ̂ = +∞). Reported with:
- **f₊**, the fraction of splits with λ̂ < +∞;
- the mean realised selective risk over splits that answered;
- the violation frequency (H3);
- a 95% CI from the nested volume bootstrap (§13).

C̄ and f₊ determine the branch of the decision tree (§14.1).

### 10.7 Key secondary endpoint: certified risk at fixed coverage
For c ∈ C10 = {0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00}, λ_c comes from the deployment half as in §10.3. U_c is the one-sided Clopper–Pearson upper bound at confidence 1 − δ/10 on the calibration error rate among answered items (τ = 0.5). The bounds are simultaneously valid over the 10 levels (Bonferroni).
- **Headline secondary number:** U at c = 0.20, averaged over splits.
- **Expected** (planning, binormal; median bound with the true risk in brackets; Table G): 0.46 (0.30) at AUROC 0.70; 0.31 (0.17) at 0.80; 0.17 (0.06) at 0.90. At full coverage: 0.62 (0.55).

This endpoint is informative even when §10.6 is vacuous.

### 10.8 Secondary grid
τ ∈ {0.3, 0.5, 0.7} × α ∈ {0.10, 0.15, 0.20, 0.25, 0.30} × δ ∈ {0.05, 0.10}, for every signal and population, each certificate individually valid at its δ. These are descriptive; they are not used to choose anything.

Also reported:
- **Risk–coverage curves** for each signal, with risk = 1{Dice < τ} and with 1 − Dice. **AURC/E-AURC** follow Zenk et al.'s protocol.
- **MedReasoner-Hard replication**, if K = 8 was run for it.

### 10.8a Certified-coverage frontier (main result in branch C; reported in every branch)
- **Bounds:** U(τ, c) = one-sided Clopper–Pearson upper bound on P(Dice < τ | answered) at λ_c, for τ ∈ T = {0.1, 0.3, 0.5, 0.7} and c ∈ C10, each at confidence **1 − δ/40** (Bonferroni over the 40 bounds), δ = 0.10. The whole surface holds simultaneously with probability ≥ 0.90.
- **Frontier:** c*(τ, α) = max{c ∈ C10 : U(τ, c) ≤ α} (0 if none), for any α. Because the bounds are simultaneous, every point read off the frontier is certified jointly, so a reader may pick (τ, α) after seeing it without losing validity.
- **Reported:** per split, then the mean over splits of U(τ, c) and of c*(τ, α) on α ∈ {0.10, 0.20, 0.30, 0.40}, with nested-bootstrap CIs; as a figure, the α-at-coverage curves per τ.
- **Expected** (`decision_tree_summary.md` Table M; binormal, n_cal 299; mean c* with P[c* > 0]): at AUROC 0.80, c*(·, 0.30) = 0.24 (τ = 0.1), 0.16 (0.3), 0.07 (0.5), 0.00 (0.7); c*(·, 0.40) = 0.54, 0.47, 0.31, 0.02. At AUROC 0.70, c*(·, 0.40) = 0.22, 0.12, 0.03, 0.00.

### 10.9 H3: validity of the guarantee
- **Statistic:** v̂ = fraction of the R = 200 splits whose deployment-half realised selective risk exceeds α.
- **Reference:** v̂ is computed on overlapping splits of one fixed dataset, so its null spread was simulated by running the full 200-split procedure on 200 simulated datasets per scenario with the `clean_MedReasoner` cell structure (`validity_summary.md` Table I). Across the 23 scenarios with mean coverage ≥ 0.05, the largest 95th percentile of v̂ is **0.180** and the largest 99th percentile **0.215**.
- **Decision:**
  - **"valid"** if v̂ ≤ 0.180;
  - **"violated"** if v̂ > 0.215 *and* the mean realised risk over splits exceeds α;
  - otherwise **inconclusive**.
- **Operating point:**
  - H3 is evaluated at the primary if C̄ ≥ 0.05.
  - Otherwise, at the smallest α in {0.25, 0.30} (τ = 0.5, δ = 0.10) whose C̄ is ≥ 0.05.
  - If neither qualifies, H3 is evaluated on the key secondary: per level, the fraction of splits whose realised risk at λ_c exceeds U_c, against δ/10 + 0.05.
- **Secondary H3b (why the unit matters):** a volume-bootstrap experiment in which the population is the empirical `clean_MedReasoner` distribution (volume-uniform, then item-uniform), so the true risk of any threshold is known exactly. B = 1,000 calibration draws of n_cal volumes, at the H3 operating point. It compares:
  - (i) the plan's one-item-per-volume calibration. **Software check:** its violation rate must be ≤ δ + 3·SE_MC = 0.128 (SE_MC = √(δ(1 − δ)/B)); otherwise the analysis stops and the code is investigated.
  - (ii) "all items of the sampled calibration volumes treated as independent", which ignores clustering. **Decision:** "ignoring clustering inflates violations" is supported if its violation rate exceeds 0.128; otherwise not supported.

### 10.10 Guarantees with different semantics (reported in every branch; main text in branches B and C)
These certify more because they promise less. They are never called "the guarantee", never enter the decision tree, and each is printed with its semantics:
- **CRC joint risk** (`rgcal.crc_joint_threshold`, B = 1): λ̂_J = the least selective rule with (Σ_cal 1{answered, Dice < τ} + 1)/(n_cal + 1) ≤ α_J, for **α_J ∈ {0.05, 0.10}**, same calibration units and splits as §10.2. Guarantee: **E[P(answer ∧ Dice < τ)] ≤ α_J, in expectation over the calibration draw** — a joint, marginal-in-expectation bound that says nothing directly about answered queries. Reported: coverage, realised joint risk, realised selective risk (no guarantee), and the **random-abstention baseline coverage α_J / p̂0** that a useless signal reaches.
- **Conformal Alignment FDR** (`rgcal.conformal_alignment_select`): conformal p-values with null "Dice < τ" and Benjamini–Hochberg at **level 0.20**, applied to a test batch of one item per deployment volume (so test and calibration units are exchangeable), per split. Guarantee: **E[false discovery proportion among selected] ≤ 0.20, in expectation over calibration and test batch**, with the test scores used at selection time. Reported: fraction selected, realised FDP.
- **Expected** (`decision_tree_summary.md` Table N; p0 0.55, binormal, AUROC 0.80): primary LTT 0.05; CRC α_J = 0.05 → coverage 0.24 (random-signal 0.09), α_J = 0.10 → 0.37 (random-signal 0.18), selective risk among answered 0.20 and 0.26; Conformal Alignment selects 0.25 of the batch at FDP ≈ 0.20.

### 10.11 Leaky calibration on the full test set (sensitivity only)
The §10.3 procedure is also run on `full` (rule V, n_cal = 483), whose calibration and deployment halves include volumes from MedReasoner's training data. Its certificate holds for the released test population, not for new patients. It is reported in the supplement in every branch, labelled "leaky", is never used for the decision tree or in the abstract, and its difference from the primary is described as a contamination effect, not as extra coverage.

---

## 11. Pillar 3: signals, groups and shift

### 11.1 Signals (MedReasoner-Soft; orientation: higher = more confident)

| Name | Definition | Role |
|---|---|---|
| **S_agree** | mean over k = 1..8 of Dice(M_0, M_k), where M_k is the joint-prompt MedSAM2 mask from chain k; S_agree = 0 if M_0 is empty | **primary signal** |
| S_conf | exp(seq_logprob / x_n_tokens) of the greedy output (geometric-mean token probability; "model confidence") | H4 comparator |
| S_ent | −coord_token_entropy of the greedy output: mean `"lower"` top-20 entropy over the digit tokens of the 8 answer coordinates (uniform weights) | H4 comparator |
| **S_pace** | −PACE of the greedy output (below) | H4 comparator (single pass) |
| S_iou | MedSAM2 predicted IoU of the kept joint mask (sample 0) | H4 comparator |
| S_sdc | Soft Dice Confidence of the kept joint mask of sample 0 (below) | pre-specified secondary (not in the Holm family) |
| *Exploratory* | Zenk-style mean pairwise Dice among samples 1..8; box dispersion (mean pairwise IoU of the 9 boxes, pre-SAM; SafeGround analogue); prompt-mode agreement (box vs points vs joint masks); reasoning-token entropy; out-of-image flag; PACE with normalised weights; a logistic combination fitted on a separate 30% of calibration volumes | secondary |

- **PACE (place-aware coordinate entropy).** For each of the 8 coordinate numbers of the greedy answer (bbox x1, y1, x2, y2; points_1 x, y; points_2 x, y), let its integer digits be d_1 … d_L (most significant first) and H_ℓ the `"lower"` top-20 entropy (nats) of the token that carries digit ℓ. If one token carries several digits, its entropy is assigned once, to the most significant digit it carries; digits after a decimal point, if any, get place values 10^−1, 10^−2, …. PACE_coord = Σ_ℓ 10^(L−ℓ) · H_ℓ (an entropy weighted by how many pixels a change of that digit moves the coordinate), and **S_pace = −(1/8) Σ_coord PACE_coord**. An unparseable answer has no mask and is a forced abstention anyway. This operationalises "weight each digit's Shannon entropy by its place value" (PACE, EMNLP 2026); the normalised-weight variant Σ 10^(L−ℓ) H_ℓ / Σ 10^(L−ℓ) is exploratory.
- **SDC.** With p_i the per-pixel probability of the kept joint mask of sample 0 (MedSAM2's low-resolution logits upsampled to 840 × 840 by its own post-processing, then sigmoid) and ŷ_i = 1{p_i > 0.5}: **S_sdc = 2 Σ_i p_i ŷ_i / (Σ_i p_i + Σ_i ŷ_i)** (0 if both sums are 0), following Borges et al. The definition is checked against the published paper at code freeze; a discrepancy is resolved in favour of the paper by amendment before any real cache is read. Logits come from §6.1.
- "Model confidence" means S_conf, the sequence likelihood. No verbalised confidence is elicited, because it would change the prompt distribution.

### 11.2 H4: which signal maximises certified coverage
- **Metric:** C̄ at the primary over the same R = 200 splits for all signals (paired).
- **Comparisons (pre-specified, one-sided):** S_agree > S_conf, S_agree > S_ent, S_agree > S_pace, S_agree > S_iou.
- **Inference:**
  - nested volume bootstrap (B = 500 outer volume resamples × 50 splits each);
  - one-sided bootstrap p-value = (1 + #{Δ*_b ≤ 0}) / (B + 1);
  - **Holm** over the 4 comparisons at FWER 0.05.
- **Decision:** S_agree is "superior" to a comparator if its Holm-adjusted test rejects; "no better" if the two-sided 95% CI of Δ includes 0; "worse" if the CI lies entirely below 0. The paper's headline coverage is S_agree's, whatever H4 finds; a better comparator is reported as such (§14.1 rule on other signals). If S_pace is "no better" or "worse" than S_agree, the paper says that a single forward pass matches K = 8 chains.
- **Degenerate case:** if all five signals in the family have C̄ < 0.02 at the primary, H4 is decided on the key secondary instead: lower U at c = 0.20 is better, with the same comparisons and Holm procedure.
- **Power:** not simulated for signal differences. From Table G, U at c = 0.20 moves from 0.31 to 0.17 between AUROC 0.80 and 0.90, so H4 can detect differences of about 0.1 AUROC; a non-rejection is not evidence of equivalence.
- **Secondary:** AUROC (correct vs error at τ = 0.5), AURC, E-AURC, Spearman with Dice, per signal (S_sdc and S_pace vs S_ent included), with cluster-bootstrap CIs.

### 11.3 H5: pooled vs Mondrian (group6)
- **Pooled:** one LTT on the pooled calibration set, applied to every cell.
- **Mondrian:** a separate LTT per cell at level δ, with the cell's own grid from the deployment half.
- **Statistic:** per cell g, excess risk E_g = mean over splits of (realised selective risk of cell g at the pooled λ̂) − α. Cells with no answered deployment items in a split contribute nothing for that split.
- **Inference:** nested volume bootstrap; one-sided test of E_g > 0; Holm over the 6 cells.
- **Decision:** "pooled calibration hides per-modality violations" is **supported** if at least one cell rejects. For each such cell, Mondrian's own realised violation frequency is reported; if it is ≤ 0.180 (§10.9), the repair is confirmed for that cell.
- **Operating point:** chosen by the same fallback as H3. If pooled coverage is < 0.05 even at α = 0.30, the pooled threshold is set to the fixed coverage c = 0.20, and E_g is measured against the pooled U_{0.20} instead of α.
- **Power** (`validity_summary.md` Table K, normal approximation): at coverage 0.20 and a true excess of 0.10, power at Holm's first step is 0.07–0.13 in the four large cells and ≤ 0.04 in PATH and US; at an excess of 0.20 it is 0.27–0.47; at coverage 0.40 and excess 0.20, 0.54–0.82. **H5 detects only large violations**; a non-rejection is not evidence that cells are safe.
- **Reported per cell:** Mondrian certified coverage vs pooled coverage; P_fire (the fraction of splits in which the cell's Mondrian certificate certifies anything; the failure probability of an issued certificate is bounded only by δ/P_fire); the minimum abstention any distribution-free method needs given the cell's observed base error μ̂_g = P(Dice < τ), max(0, (μ̂_g − α)/(1 − α)), which separates "the signal is weak" from "the target is infeasible"; the uncertifiable cells (§12).

### 11.4 H6: shift across modalities and super-categories
**H6 (leave-one-cell-out, LOCO).**
- For each cell g, calibrate on the other five cells (one item per volume from a random 50% of their volumes, R = 200) and deploy on the deployment half of g.
- **Statistic and inference:** as in H5, with the shift excess risk E_g^LOCO compared against α. Holm over the 6 cells.
- **Decision:** "the guarantee does not transfer across modalities" is supported if at least one cell rejects. Also reported: E_g^LOCO − E_g^Mondrian, and a score-distribution shift diagnostic (two-sample KS on S_agree, cell vs rest).
- **Secondary:** CT + MRI → all other cells (the only direction with large sources).

**H6b: leak → clean shift (secondary, single test).**
- Within CT and MRI (rule V: 210 MedReasoner-leaked volume groups, 279 clean ones), per split: 105 clean volumes form the clean calibration arm, the remaining 174 clean volumes the deployment set, and 105 of the 210 leaked volumes the leaked calibration arm (one item per volume in both arms; R = 200).
- At the fixed coverage c = 0.20 (λ_c from the deployment set's label-free scores, so both arms face the same rule and the same realised risk), compare the calibration error rates: **Δ = r̂_clean − r̂_leak** (mean over splits). Positive Δ means leaked-volume calibration under-estimates the risk on new patients.
- **Decision:** "calibration on leaked volumes under-estimates risk" is supported if the one-sided 95% nested-bootstrap lower bound of Δ is > 0; refuted if the upper bound is < 0; otherwise inconclusive. Also reported: the fraction of splits in which the realised deployment risk exceeds each arm's U_{0.20}, and each arm's LTT certified coverage at the H3 operating point.

**H6c: super-category shift defined by U-MRG-6K (confirmatory, single test).**
- **Populations:** `clean_MedReasoner` (rule V) restricted to the two halves of §2.6, with the 35 shared groups dropped: **source = 6K half (571 items / 343 groups), target = complement (571 / 223)**.
- **Design, per split r (R = 200):** the target groups are split 50/50 (stratified by group6) into a target-calibration and a target-deployment half. The **shift arm** calibrates on one item per volume from a random 50% of source groups (stratified by group6; n ≈ 171). The **within-target reference arm** calibrates on one item per volume of the target-calibration half (n ≈ 110). The grid comes from the target-deployment half's label-free scores (§10.3), and both arms are applied to the same target-deployment half.
- **Statistic:** E^shift = mean over splits of (realised selective risk on the target-deployment half at the shift arm's λ̂) − α; E^within likewise.
- **Inference and decision:** one-sided nested-bootstrap test of E^shift > 0 at level 0.05 (single test, no Holm). "The guarantee does not transfer across finding/anatomy super-categories" is supported if it rejects. Also reported: E^shift − E^within with its CI, and the KS score-shift diagnostic.
- **Operating point:** the H3 fallback; if the source certifies < 0.05 coverage even at α = 0.30, the fixed coverage c = 0.20 is used and the realised target risk is compared with the source arm's U_{0.20}.
- **Power** (`decision_tree_summary.md` Table O): at coverage 0.20, 0.43 for a true excess of 0.10 and 0.86 for 0.20.
- **Descriptive companions:** the reverse direction (complement → 6K half); MRI only (128 / 64 → 221 / 61, the only modality with enough clean items on both sides); `clean_shared_strict` (272 / 188 → 381 / 142); `full` (1,060 / 587 → 1,088 / 337, leaky).
- **Caveats stated in advance:** the partition is confounded with modality (PATH, fundus and OCT only in the target; dermoscopy and mammography only in the source), so MRI-only is shown beside the pooled result. For MedPLIB it would also be confounded with contamination (MeCoVQA same-volume 50.5% vs 22.9%), so H6c is run for MedReasoner only. It is not the MedReasoner paper's Table 6 setting: our models saw all super-categories in training.

### 11.5 H7: the segmenter's predicted IoU is informative only for frozen segmenters
- **Models:** MedReasoner-Soft (frozen MedSAM2) and the MedSAM2 oracle (reference) vs the end-to-end models whose decoders were fine-tuned without an IoU loss: MedPLIB (SAM-Med2D), LISA (SAM ViT-H), and Citrus-V (SAM2-L) if included.
- **Data:** `clean_shared_strict` (769 / 344), greedy outputs.
- **Statistic:** AUROC of `seg_pred_iou` for predicting Dice ≥ 0.5, per model, with volume-cluster bootstrap CIs. The difference AUROC_MedReasoner − AUROC_m is computed per end-to-end model, with a paired bootstrap.
- **Decision:**
  - **Supported** if MedReasoner's AUROC CI lower bound > 0.60 *and* every end-to-end model's difference rejects ≤ 0 (Holm over end-to-end models, one-sided 0.05).
  - **Refuted** if any end-to-end model's AUROC point estimate ≥ MedReasoner's.
  - Otherwise inconclusive.
- **Caveat:** AUROCs are computed on each model's own error set, so base rates differ by model.

### 11.6 "Unanimously wrong" check (descriptive, pre-specified)
Per cell: the fraction of items whose 8 sampled masks all agree (min pairwise Dice ≥ 0.8) while Dice(M_0, G) < τ. This rate bounds what any agreement score can certify. It is the empirical counterpart of the power analysis's "confidently wrong" fraction u (Table H), and the paper reports it next to H4.

---

## 12. Small cells and uncertifiable groups
- **Uncertifiable:** a cell is "uncertifiable at (α, δ)" if n_cal < 1.5·m0(α, δ), because then j0 does not exist. At the primary (1.5·m0 = 16.5) this applies to PATH wherever its n_cal is 10 (`clean_MedReasoner`, `clean_shared_strict`). Where PATH has n_cal 19 (`MedReasoner_trainvol_removed`) or 20 (`clean_MedPLIB`, `clean_BiomedParse`, `full`), j0 exists but testing can start only at c ≥ 0.87 or 0.83; US (22 in `clean_MedReasoner`) can start only at c ≥ 0.75. Such cells are practically uncertifiable (`power_summary.md` Table C: PATH 0.00 (0.00) at every simulated AUROC up to 0.90), but they are not "uncertifiable" in the sense above. At α = δ = 0.10 (1.5·m0 = 33) PATH is uncertifiable in every population, `full` (n_cal 20) included.
- **On `clean_shared_strict`:** PATH (10) is uncertifiable; XR+MG (20) and US (22) can start only at c ≥ 0.83 and 0.75; CT (31) at 0.54.
- **What is reported for an uncertifiable cell:**
  - "uncertifiable at n_cal = …; needs ≥ … answered";
  - Mondrian coverage = 0, so the cell abstains;
  - the pooled threshold's realised risk in that cell, labelled **"no guarantee"** with its CI.

  The pooled threshold is never presented as a per-cell guarantee.
- **Hierarchical fallback (secondary):** cells that cannot certify even 50% coverage (n_cal < 3·m0 = 33) are merged into one "small-cell pool" (PATH + US for `clean_MedReasoner`, n_cal 32) and calibrated together. The guarantee then holds for the pool, not for each member cell, and is reported that way.
- **Power expectations** for Mondrian cells at the primary (`power_summary.md` Table C; binormal, p0 0.55, AUROC 0.90): CT 0.14 (0.42), MRI 0.13 (0.38), XR+MG 0.07 (0.18), ENDO+DERM+FUNDUS+OCT 0.16 (0.49), PATH 0, US 0. At AUROC 0.80 every cell is ≤ 0.02. **Per-cell guarantees are expected to be mostly vacuous**, and the paper says so. H5 does not depend on Mondrian certifying; it tests pooled violations.
- **Never reported:** per-modality guarantees for OCT (17 items) or mammography (23 items) alone.

---

## 13. Statistical conventions
- **Cluster bootstrap.** The unit of resampling is the volume group. A resampled volume that appears twice gets a new ID (Field & Welsh). Fixed-quantity CIs (Dice means, AUROC, β̂) use B = 2,000 percentile intervals. Split-based endpoints (certified coverage, excess risk, Δ of H6b) use a **nested bootstrap**: B = 500 outer volume resamples × 50 splits each. **Within each split, all copies of an original volume are assigned to the same side** (the split is drawn on original volume IDs, then expanded), so a volume never sits in both calibration and deployment; in calibration, one item is drawn per copy. Point estimates always use the original data with R = 200.
- **Multiplicity:**
  - H4: Holm over 4 comparisons.
  - H5: Holm over 6 cells.
  - H6 (LOCO): Holm over 6 cells.
  - H7: Holm over the 2–3 end-to-end models.
  - H1, H2, H3, H6b and H6c are single decisions.
  - There is no adjustment across hypotheses; each answers a different question.
  - Everything not listed as a hypothesis is descriptive (95% CIs, no p-values).
- **Software.** `rgcal` (offline, CPU) implements §10–§11. The primary certification uses the call of §10.3 (fixed grid, `start="top"`); unit tests must reproduce `power_ltt.py`'s fixed-sequence selection on simulated inputs before real data are analysed.
- **Blinding.** Calibration and analysis code is written and tested on synthetic predictions in the schema format before any real cache is read. The first real analysis run executes the frozen code end to end.

---

## 14. Decision tree, stopping and reframing

### 14.1 Decision tree for pillar 2 (fixed before any result)
The branch is determined once, on the original data, by the primary endpoint (§10.6): C̄ and f₊ of S_agree at (0.5, 0.20, 0.10), pooled `clean_MedReasoner`.

| Branch | Condition | Planning probability (Table L) |
|---|---|---|
| **A: certifiable at useful coverage** | C̄ ≥ 0.10 and f₊ ≥ 0.50 | AUROC 0.80: 0.07; 0.85: 0.60; 0.90: 0.96 |
| **B: certifiable, marginal** | not A, and C̄ ≥ 0.02 and f₊ ≥ 0.50 | AUROC 0.80: 0.26; 0.85: 0.07 |
| **C: vacuous** | C̄ < 0.02, or f₊ < 0.50 | AUROC 0.70: 0.99; 0.80: 0.68; 0.85: 0.33; u = 0.15 at 0.90: 0.94 |

**What is reported in every branch:** pillar 1 (H1, H2), the primary endpoint with its CI, the key secondary (§10.7), the frontier (§10.8a), H3, H4, H5, H6, H6b, H6c, H7, the unanimously-wrong rate, the secondary guarantees (§10.10) and the leaky sensitivity analysis (§10.11, supplement only).

**Branch A — framing: "reliable grounding is achievable at X% coverage".**
- Headline: "Among answered queries, P(Dice < 0.5) ≤ 0.20 with 90% confidence, answering C̄ = X% of new-patient queries (volume-level, leakage-free calibration)", with the realised selective risk and v̂.
- Main text order: guarantee → signals (H4) → per-modality validity (H5/H6/H6c) → frontier as a figure.
- Working title 1 (`paper_skeleton.md`).

**Branch B — framing: "certifiable, but only for a small fraction of queries".**
- The primary number is still stated first (C̄ = X%, f₊ = Y), followed immediately by the frontier (§10.8a) and the "what it would take" analysis (§14.3).
- The secondary guarantees (§10.10) appear in the main text with their semantics, to show what weaker promises buy.
- Working title 2.

**Branch C — framing: "current medical reasoning grounders cannot be certified at clinically useful levels with the data available — here is what it would take".**
- The **main result is the certified-coverage frontier** (§10.8a): which (τ, α) pairs *are* certifiable, at what coverage, simultaneously.
- Then the "what it would take" analysis (§14.3), the unanimously-wrong rate and Table H as the explanation, and the per-cell feasibility minimum abstention (§11.3).
- Then the secondary guarantees (CRC joint risk, Conformal Alignment FDR) with an explicit box stating that they bound different quantities (joint risk in expectation; batch FDR in expectation), together with their random-signal baselines.
- H3, H5, H6 and H6c use their fallback operating points; H4 uses its degenerate rule if all signals are below 0.02.
- The validity result (H3) and the negative result are both reported as findings, not failures. The target venue may shift to the UNSURE / MIDL framing (`paper_skeleton.md`).
- The abstract never states a certified coverage that was not achieved, and the leaky full-test calibration is never used to rescue a headline.

**Rule on other signals.** The branch is decided by S_agree only. If S_agree is in B or C but another H4 signal would be in A, the paper reports that signal's certificate **re-run at δ/5** (Bonferroni over the five signals of the H4 family, which makes the post-hoc choice valid), labelled as selected after seeing results. The framing then follows the branch of that δ/5 certificate, and the H4 result is quoted alongside.

### 14.2 Stopping and deviation rules
1. **Reproduction gate fails (§8.2):** stop and investigate; downstream only after an amendment.
2. **Sampled chains identical** after the configuration check (§5): proceed, and report signal degeneracy as a finding. S_agree will then be near-constant, and H4 is likely to favour other signals.
3. **Primary vacuous** (branch C): a pre-specified outcome, not a failure; §14.1 applies.
4. **H2 "erratum":** the benchmark becomes a short section (see §9.2).
5. **Authors confirm the bug or release corrected targets** before submission: their targets are adopted only if they agree with `gt_box` on ≥ 99% of items (IoU ≥ 0.9); otherwise ours are kept and the differences reported. Dice is unaffected either way.
6. **New contamination evidence** (e.g. the 202 unverifiable BiomedParse items, Citrus-V lists, segmenter corpora, sequence ranges for CVC-ClinicDB): the flags are updated by amendment *before* any model-specific result on the affected items is examined if possible. Otherwise both versions are reported.
7. **GPU budget overrun:** drop, in order: Hard K = 8; the MedReasoner colour control; the prompt-robustness subset; the colour analysis; Citrus-V. The primary (MedReasoner-Soft greedy + K = 8) is never dropped.
8. **Any other deviation** is an amendment in §16, stating whether results had been seen.

### 14.3 "What it would take" (branches B and C; descriptive, method fixed now)
- **W1, empirical ceiling:** on all `clean_MedReasoner` volumes (volume-weighted), the largest grid coverage at which the empirical selective risk of S_agree is ≤ α. If it is 0, no amount of calibration data certifies (τ, α) with this signal.
- **W2, data needed:** resample volumes (with replacement) from `clean_MedReasoner` to build calibration sets of n ∈ {299, 600, 1,000, 2,000, 5,000}, run §10.3 against the empirical population as deployment, and report E[certified coverage] and P[coverage > 0]; the smallest n reaching E ≥ 0.10 and ≥ 0.20. Labelled an extrapolation (the empirical distribution stands in for the population).
- **W3, signal needed:** the binormal AUROC at which the planning simulation, run at the observed base rate p̂0, gives E[coverage] ≥ 0.10 at n_cal = 299, next to the observed AUROC of S_agree with its CI.
- **W4, per cell:** the feasibility minimum abstention (μ̂_g − α)/(1 − α) and P_fire (§11.3).

---

## 15. Outputs → paper

| Paper element | Content | Plan section |
|---|---|---|
| Table 1 | Audit: mis-scaled targets, leakage per model (package flags and rule V), clean subsets, colour | §2 |
| Table 2 | Re-evaluation: Dice / IoU / upstream pDice (paper-definition pDice in the supplement) per model on full vs clean_shared_strict (+ oracle, BiomedParse rows) with CIs; H2 verdict (raw and within-cell) | §9 |
| Table 3 | Certified coverage and U_{0.20} per signal at the primary; H4 | §10.6–§11.2 |
| Fig. 1 | Pipeline: reasoner → K chains → MedSAM2 → signal → LTT threshold | §10.3 |
| Fig. 2 | Branch A: risk–coverage curves with simultaneous bounds U_c. Branches B/C: the certified-coverage frontier (§10.8a), with U_c as an inset | §10.7, §10.8a |
| Fig. 3 | Per-cell realised risk: pooled vs Mondrian vs LOCO (H5/H6), with H6c as an extra panel | §11.3–§11.4 |
| Box (B/C) | Guarantees with different semantics (CRC joint, Conformal Alignment FDR) and their random-signal baselines | §10.10 |
| Supplement | H1, H3, H3b, H6b, H6c companions, H7, unanimously-wrong, secondary grid, leaky calibration, `rgcal`-default sensitivity, colour, "what it would take", sensitivity analyses | §9–§14 |

---

## 16. Amendments
*(none at freeze)*

**Amendment 1 (2026-11-17; approved by the project lead; no GPU output seen).** MedReasoner-Soft and -Hard receive the question verbatim (`items.jsonl` `prompt_medreasoner`, unstripped), as upstream `eval/eval.py` @ `920fc2c` and MedReasoner's RL training prompts do; §4's whitespace stripping now applies to the other models only. Effect: one trailing space on 7 of 2,480 items (rows 349, 390, 447, 538, 645, 829, 1154). Reason: the §8.2 reproduction gate compares against numbers produced from unstripped prompts. The MedReasoner `build_prompt()` manifest lines change from `860e11be…` to `87274d93…`. Source: `docs/amendments_pending/inference.md` A.

**Amendment 2 (2026-11-18; approved by the project lead; no GPU output seen).** Clarifies §5's pilot and engine wording; operational only, no confirmatory analysis changes. (a) The 50-item pilot is a seeded random sample of the 2,480 test items (`--sample 50 --seed 0`), because the first 50 rows of `items.jsonl` are all MRI; the §5 diversity gate ("first 20 items") and the K-fallback measurement ("first 50 items") are applied to the first 20 / all 50 items of that pilot, in pilot order. (b) MedReasoner runs on offline vLLM 0.8.5 (`LLM.generate`) with every sampling field passed explicitly in `SamplingParams` (greedy for sample 0; `n=8`, T = 1.0, top_p = 1.0, top_k = −1, repetition penalty 1.05, max_tokens 2,048, 20 log-probs, `seed=item_seed` for samples 1..8). This is equivalent to the server launched with `--generation-config vllm` described in §5, since explicit parameters override the checkpoint's `generation_config.json`; the §5 diversity gate verifies it. (c) For the record: the adapter's per-item seed was corrected on 2026-11-18 to equal §5's `int(sha256(item_id)[:8], 16)` exactly (a code fix, not a plan change).

**Amendment 3 (2026-11-26; approved by the project lead; written AFTER MedReasoner-Soft results had been seen).** (a) On 22 Nov 2026, after the MedReasoner-Soft run and a go/no-go readout (a project-management rule outside this plan, which read "stop"), the remaining models of §3 (MedReasoner-Hard, the MedSAM2 oracle, MedPLIB, LISA) were not run. (b) On 26 Nov 2026, after an external review of the draft paper, that decision was reversed: the MedSAM2 oracle, MedReasoner-Hard and MedPLIB are run exactly as specified in §3–§6 (weights, prompts, decoding, mask thresholds and analyses unchanged); LISA is run if the same session allows. (c) Because (a) and (b) were decided after Soft results were seen, every analysis that uses these models (H2, H7 and the oracle reference) is reported as specified in this plan, together with this disclosure. Nothing else in the plan changes; Citrus-V stays excluded under §3.2.

---

### Appendix A. Files
- **Power scripts** (all run with `.venv/bin/python -I`, deterministic given their seeds; about 3 minutes in total on an M4):
  - `docs/power/video_sources.py --flags <flags CSV> --train-rows <audit meta>/train_rows.jsonl --out docs/power/outputs` → `video_source_overrides.csv`, `video_sources.md`
  - `docs/power/cell_counts.py --flags <flags CSV> --overrides docs/power/outputs/video_source_overrides.csv --out docs/power/outputs` → `cell_counts.{csv,md}`, `m0_table.csv`
  - `docs/power/dice_scenarios.py --out docs/power/outputs` → `tau_to_base_error.{csv,md}`
  - `docs/power/power_ltt.py --cells docs/power/outputs/cell_counts.csv --out docs/power/outputs` → `power_design.csv`, `power_grid.csv`, `power_ucb.csv`, `power_usweep.csv`, `power_summary.md`, `primary_selection.md`
  - `docs/power/validity_sim.py --cells … --out docs/power/outputs` → `validity_h3_reference.csv`, `validity_stratified.csv`, `power_cells_h5h6.csv`, `validity_summary.md`
  - `docs/power/decision_tree_power.py --cells … --out docs/power/outputs` → `decision_tree_branches.csv`, `decision_tree_frontier.csv`, `decision_tree_semantics.csv`, `power_h6c.csv`, `decision_tree_summary.md`
- **Manifest:** `docs/power/outputs/prereg_sha256.txt`.
- **References:** `docs/references.bib`.

### Appendix B. Pre-freeze revision record
The builder draft was reviewed for internal consistency before this version was saved. Changes made before freezing (no model output existed at any point):
- Corrected targets defined as the benchmark package's rule-rescaled `gt_box`/`gt_points` (the draft used mask-derived boxes and fitted factors, which would have changed IoU on correctly-scaled items).
- Baseline prompts quoted exactly as the adapters build them; MeCoVQA-G's actual template cited; MedPLIB's upstream 0.1 mask threshold and fallback-mask handling adopted.
- Rule V (video-level grouping of CVC-ClinicDB and PolypGen) added; all sizes and power numbers recomputed (n_cal 310 → 299).
- H2 "headline" now also requires the within-cell contrast; (b) uses |lead_full| with a 2-point floor.
- PACE added to H4 (Holm over 4) and SDC as a secondary signal, with the cache requirements they imply.
- H1 split into clean and leaked strata; H3 thresholds re-derived from whole-dataset simulations; H3b, H6b decision rules added; nested bootstrap keeps copies on one side of each split; stratified draw checked by simulation.
- H6c (U-MRG-6K super-category shift), the colour analysis's exact conditions, the certification call in `rgcal` terms (fixed grid, `start="top"`, start count fixed), the decision tree, the frontier, the secondary guarantees and the leaky sensitivity analysis added.
- When the text was saved to `docs/analysis_plan.md` (2026-11-04, after a final review of the saved text; still before any GPU run): §12 corrected. The draft said PATH is uncertifiable "in every clean population". At the primary that holds only where PATH's n_cal is 10; at n_cal 19–20, j0 exists at c = 0.87 or 0.83. The manifest also gained the sha256 of the three 3 Nov check notes named in the header. The superseded text's hash (`3e2df1e3…f5a1`) is kept as a comment in the manifest.
