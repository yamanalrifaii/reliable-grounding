# Competitor scan: statistical guarantees for language-driven segmentation, and U-MRG-14K re-evaluations

*Checked 4 November 2026 for the paper "reliable language-driven medical grounding". This is a literature check only: nothing from any repository was installed or run. Downloads (Semantic Scholar, OpenAlex, OpenCitations and arXiv API responses, GitHub/HF metadata) are in `/private/tmp/claude-501/-Users-yamanalrifai/45c5415f-bd3f-4df1-86cd-1f5f57bff0c3/scratchpad/build/competitors/dl/`. The fetch and screening scripts are in `/private/tmp/claude-501/-Users-yamanalrifai/45c5415f-bd3f-4df1-86cd-1f5f57bff0c3/scratchpad/build/competitors/scripts/`.*

This scan extends the 3 November novelty check (`research_notes/Reliable grounding paper checks/novelty.md`). That check could not read the citing-paper lists of SafeGround, MedVeriSeg, Zenk et al. and LISA, because Semantic Scholar returned HTTP 429. This pass reads them, adds the citing lists of Conformal Alignment, "Adapt or Calibrate?" and Seg-Zero, and repeats the keyword searches for anything posted since.

**The question.** Has any paper, published or preprint up to 4 November 2026, done either of the following?
- **(A)** Given a statistical guarantee (conformal prediction, Learn-then-Test, risk control, or selective prediction with a certified error rate) for **language-driven, referring, reasoning or MLLM-based segmentation**, medical or not.
- **(B)** Re-evaluated or corrected **U-MRG-14K**.

---

## 0. Verdict

**No competing work was found for (A) or (B).** The novelty claim in `novelty.md` §6 still stands. The scan did turn up eight newer papers that the paper should cite or use as baselines (§4).

| Question | Answer | Closest work |
|---|---|---|
| (A) Guarantee for language-driven / referring / reasoning / MLLM segmentation | **None found.** All guarantees for MLLM grounding found so far are for GUI click points, objects chosen from a set, video intervals, agent actions or text answers. All guarantees on masks are for conventional segmenters that take no language input. | SafeGround (GUI points, FDR via Clopper–Pearson). Surrogate Uncertainty for Black-box Visual Grounding (new: conformal sets over candidate objects for robot grounding). Wundram et al. and ConfIC-RCA (Dice intervals for conventional segmenters). |
| (A′) Guarantee on mask quality for promptable foundation segmenters (SAM, MedSAM, BiomedParse) | **None found.** ConformalSAM only filters pseudo-labels. CA-WCP gives volume intervals for MedSAM-style 3D segmentation, and an MLLM only reads them. | Unchanged from `novelty.md` §2b. |
| (B) Third-party re-evaluation or correction of U-MRG-14K | **None found.** All 12 Semantic Scholar citers of MedReasoner are the same 12 as on 3 November. Only MedPixel reports U-MRG-14K numbers, and it copies the baselines from MedReasoner's table. [Issue #4](https://github.com/PRIS-CV/MedReasoner/issues/4) is still open with 0 comments. The HF dataset still has only its two 2025-07-12 commits. | MedPixel ([2608.09818](https://arxiv.org/abs/2608.09818)) |
| Threat from the citing papers that the earlier pass could not check | **Low.** No citer of SafeGround, MedVeriSeg, MedReasoner, Zenk et al., Conformal Alignment, "Adapt or Calibrate?", Seg-Zero or LISA (filtered) gives a guarantee for segmentation masks. See §3 for counts and coverage gaps. | — |

**The nearest new work** is *Surrogate Uncertainty for Black-box Visual Grounding* ([2610.39798](https://arxiv.org/abs/2610.39798), 29 Oct 2026).
- What it does: it places conformal prediction on top of a Bayesian surrogate for a black-box VLM that chooses which **object** a language instruction refers to, for a robot.
- How it differs: there are no masks and no Dice, it is not medical, and it has no groups or selective-risk certificate on segmentation quality.
- How to use it: cite it in related work as "conformal grounding exists at object-selection level".

**The most useful new work for the method** is PACE ([2609.24277](https://arxiv.org/abs/2609.24277), EMNLP 2026).
- What it shows: for GUI click confidence, it weights the Shannon entropy of each coordinate digit by its place value, and this beats K-sample baselines on AUROC and selective accuracy.
- Why it matters: MedReasoner also emits box and point coordinates as digit tokens. Plain coordinate-token entropy is therefore no longer the strongest single-pass baseline.
- What to do: add PACE as a signal (§4, item 1).

---

## 1. What was searched

### 1.1 Citing-paper lists (the gap left on 3 November)

| Seed paper | Semantic Scholar citers (fetched / reported) | OpenAlex citers | Screened how | Competing hits |
|---|---|---|---|---|
| SafeGround [2602.02419](https://arxiv.org/abs/2602.02419) | 7 / 7 | 0 (arXiv record not linked to citers) | all read | 0 |
| MedVeriSeg [2604.10242](https://arxiv.org/abs/2604.10242) | 0 (citations endpoint returned an empty list) | 0 | — | 0 |
| MedReasoner [2508.08177](https://arxiv.org/abs/2508.08177) | 12 / 12 | 1 (survey) | all read | 0 |
| Zenk et al. [2406.03323](https://arxiv.org/abs/2406.03323) | S2_ZENK | 20 (MedIA record; DOI-indexed, so coverage is good) | all titles; abstracts of the 9 on QC / failure detection | 0 |
| Conformal Alignment [2405.10301](https://arxiv.org/abs/2405.10301) | 75 / 75 | 11 | all 75 titles; guarantee filter flagged 11, all read | 0 (none involves images beyond classification or report text) |
| "Adapt or Calibrate?" [2606.15910](https://arxiv.org/abs/2606.15910) | 3 (count call was rate-limited; the citations call returned 3) | 0 | all read: PathJev (2610.32478), Confident but Unreliable (2608.02790), ReLope (2603.24787) | 0 |
| Seg-Zero [2503.06520](https://arxiv.org/abs/2503.06520) | 261 (count call was rate-limited; the citations list returned 261) | 0 (arXiv record not linked) | guarantee filter: 4 flagged. LISA-style filter: 42 flagged. All 42 titles read; abstracts read for the 4 that mention abstention plus XFlow | 0. All abstention found is *trained* target-absent rejection, with no certificate: HalluSegBench/RobustSeg, CFCamo, Rex-Thinker, AgroGround, XFlow. |
| LISA [2308.00692](https://arxiv.org/abs/2308.00692) | 1,122 returned on the second attempt (1,027 with abstracts). The first attempt ended in 429; the count call was rate-limited. | 461 (CVPR 2024 record) | Guarantee filter: 6 flagged, all false positives. LISA filter: 201 flagged on S2 and 95 on OpenAlex. All titles read; abstracts read for every rejection, abstention, uncertainty, verification or medical-grounding hit (about 25). | 0 |

**Screening rules** (`scripts/screen.py`, run on title and abstract):
- **Guarantee filter.** A paper is flagged if it contains a guarantee term and also a segmentation/grounding/MLLM term.
  - Guarantee terms: conformal, risk control, Learn-then-Test, selective prediction/risk, abstain/abstention, distribution-free, finite-sample, coverage guarantee, FDR, certified, statistical guarantee.
  - Segmentation/grounding/MLLM terms: segment, ground, referring, mask, pixel, SAM, MLLM, VLM, vision-language.
- **LISA filter** (as the task asked). A paper is flagged if its title mentions any of:
  - a medical term: medical, clinical, radiology, pathology, surgery, endoscopy, CT, MRI, X-ray, ultrasound, biomedical, lesion, tumour, organ;
  - an uncertainty/reliability term: uncertainty, conformal, abstain, calibration, reliability, trust, hallucination, risk, selective, reject, confidence, robust, failure, verification, false premise.

  A paper is also flagged if its abstract contains a guarantee term.
- Every flagged paper was read by hand. Where an abstract was missing, it was pulled from the arXiv API.

**Access notes:**
- **Semantic Scholar** (unauthenticated) returned HTTP 429 for most requests during the session. The fetcher waited 15 → 30 → 60 → 90 → 120 s between retries and 4–6 s between successful calls, so each seed took 5–20 minutes.
- **OpenAlex** links almost no citations to arXiv-only records. SafeGround, MedVeriSeg, "Adapt or Calibrate?" and Seg-Zero all show 0 there. Treat OpenAlex as a supplement only. Its cursor paging now returns 401 after the first page, so page-number paging was used.
- **OpenCitations** (DOI only) gave 212 DOI citers for LISA (CVPR) and 8 for Zenk (MedIA), with no titles. These were not used beyond confirming that OpenAlex's LISA list (461) is the larger one.
- **Google Scholar** returned its robot check ("please prove you are not a robot") on the first plain request. Per the task rules, nothing further was tried.

### 1.2 Keyword searches (anything new since 3 November, and anything the citation graphs miss)
- **arXiv API**, about 20 abstract/title queries in four batches, sorted by date (`dl/arxiv_q1.txt` … `arxiv_q4.txt`). They covered:
  - conformal ∧ (reasoning / referring / text-guided / text-prompted segmentation, pixel grounding)
  - (risk control ∨ LTT ∨ selective risk/prediction) ∧ (segmentation ∨ grounding) ∧ (MLLM ∨ VLM)
  - (conformal ∨ risk control ∨ abstention) ∧ segmentation ∧ medical ∧ (language ∨ MLLM ∨ VLM)
  - "U-MRG" ∨ "MedReasoner"
  - (conformal ∨ risk control) ∧ (SAM ∨ MedSAM ∨ promptable)
  - Dice ∧ (conformal ∨ risk control ∨ selective)
  - Mondrian ∧ (segmentation ∨ grounding ∨ modality)
  - reasoning/referring segmentation ∧ (uncertainty ∨ calibration ∨ failure detection)
  - (MedPLIB ∨ BiomedParse ∨ MediSee ∨ Citrus-V ∨ UniBiomed ∨ IMIS) ∧ (uncertainty ∨ conformal ∨ selective)
  - title-only (conformal ∨ risk control ∨ selective ∨ abstain ∨ certified ∨ guarantee) ∧ (segmentation ∨ grounding ∨ mask)
- **Web search**, about 15 queries. These included each seed's exact title in quotes, to find reference lists that cite it, and "U-MRG-14K".
- **GitHub and Hugging Face:**
  - MedReasoner issues: still #1–#4 only. #4 (coordinate scaling) is open with 0 comments.
  - `zzzyzh/U_MRG_14k`: still only the 2025-07-12 commits; its only discussion is the parquet-converter bot.
  - Two related HF datasets exist. Neither is a correction:
    - `zzzyzh/U_MRG_6k`, from the same author (2025-07-31): a smaller 6,646 / 1,297 variant with the same schema plus a `health` field.
    - `umrrrrrrr/UMRGEN` (2025-12-11): a single opaque `umrgen.zip` with no card and 3 downloads.

---

## 2. Potentially competing works

"Threat" means how likely a reviewer is to say "this was already done" because of the work: **H** high, **M** medium, **L** low. Rows marked *new* were not in `novelty.md`.

### 2.1 A guarantee, and language-driven grounding, but no masks

| Work | What it guarantees | Overlap with our paper | Threat |
|---|---|---|---|
| **SafeGround** ([2602.02419](https://arxiv.org/abs/2602.02419), ICLR 2026) | FDR among accepted GUI click predictions ≤ α with probability 1−δ (Clopper–Pearson upper bound, threshold picked by sup-scan), using the dispersion of K = 10 sampled clicks. | Same selective-risk logic and the same "sample K, measure spread" signal. It uses points in a GUI, not masks: no Dice, no medical data, no groups or shift, and only one baseline signal. | **M** (the "SafeGround for medical masks" framing). Pre-empt it with mask quality, the clustered exchangeable unit, the signal study and Mondrian/shift. |
| *new* **Surrogate Uncertainty for Black-box Visual Grounding** ([2610.39798](https://arxiv.org/abs/2610.39798), Zhang, Hu, Bai, Xiao, Hsu; 29 Oct 2026) | An external Bayesian surrogate fitted on a calibration-set neighbourhood gives per-query uncertainty, which is then fed into conformal prediction (prediction sets over candidate objects) or into active grounding. This is marginal coverage under exchangeability. | Conformal plus language grounding, with the VLM treated as a black box. It works at object-selection level for robots: no masks, no medical data, no selective-risk certificate, no groups. | **L–M.** Cite it in related work. |
| Argus ([2606.25760](https://arxiv.org/abs/2606.25760), NeurIPS 2026) | Split-conformal click disks, alongside a 27-method UQ benchmark for GUI grounding. Coverage breaks when calibration and test interfaces differ. | Signal comparison and a shift experiment, but in the GUI domain. | L |
| *new* CORA ([2604.09155](https://arxiv.org/abs/2604.09155)) | CRC-calibrated execute/abstain rule for a VLM GUI agent's actions (risk budget on harmful actions). | CRC abstention for a VLM, applied to actions rather than grounding quality. | L (optional cite) |
| COVER ([2608.07434](https://arxiv.org/abs/2608.07434)) | Conformal interval coverage for video temporal grounding. | Language grounding with coverage, but intervals rather than masks and not selective. | L |
| TRON ([2410.08174](https://arxiv.org/abs/2410.08174)), Conformal Alignment ([2405.10301](https://arxiv.org/abs/2405.10301)), "Adapt or Calibrate?" ([2606.15910](https://arxiv.org/abs/2606.15910)), Look Again Before You Abstain ([2606.16667](https://arxiv.org/abs/2606.16667)) | Conformal or LTT guarantees on MLLM/VLM **text** outputs. Conformal Alignment covers radiology reports (FDR of selected outputs). "Adapt or Calibrate?" covers medical VQA selective risk with certified coverage. | Same statistical form; text, not masks. | L (already cited) |

### 2.2 A guarantee on masks, but no language input

These are unchanged from `novelty.md` §2b–2c: Wundram et al. ([2407.13307](https://arxiv.org/abs/2407.13307)), ConfIC-RCA ([2503.04522](https://arxiv.org/abs/2503.04522)), Mossina et al., Davenport, CONSIGN, sem-CRC, CCRA, ConformalSAM, CA-WCP ([2610.09392](https://arxiv.org/abs/2610.09392)), and the Mondrian/site/organ CRC papers ([2606.20115](https://arxiv.org/abs/2606.20115), [2608.18193](https://arxiv.org/abs/2608.18193), [2610.35035](https://arxiv.org/abs/2610.35035), [2608.16748](https://arxiv.org/abs/2608.16748)).

New in this pass, all with conventional segmenters and none with a language input:
- Conformal Adaptation ([2610.19189](https://arxiv.org/abs/2610.19189)): CRC certifies low-resolution regions for adaptive compute.
- Thyroid nodule CP ([2610.13604](https://arxiv.org/abs/2610.13604)): pixel-level split CP.

Neither changes the picture. **Threat: L.**

### 2.3 Selective prediction or abstention for segmentation without a guarantee (conventional segmenters)

| Work | What it does | Overlap | Threat |
|---|---|---|---|
| *new* **Soft Dice Confidence** ([2402.10665](https://arxiv.org/abs/2402.10665) v6; *Machine Learning*, Springer 2026, doi [10.1007/s10994-026-07096-w](https://link.springer.com/article/10.1007/s10994-026-07096-w)) | Image-level abstention for segmentation with Dice as the target. Derives the Dice-optimal confidence estimator and a linear-time approximation (SDC), tested on six medical tasks including OOD. No finite-sample guarantee. | The closest "selective segmentation scored by Dice" work. It covers conventional pixel-probability models only: no language input and no certificate. SDC needs per-pixel probabilities, which SAM/MedSAM2 logits give, so it is usable as one more score for MedReasoner's frozen segmenter. | **M** for "selective segmentation is not new". Cite it and add SDC as a baseline signal. |
| Zenk et al. ([2406.03323](https://arxiv.org/abs/2406.03323), MedIA 2025) | Risk–coverage (AURC, risk = 1−Dice). Pairwise Dice across ensemble members is the best failure detector. | Same protocol and agreement signal; conventional ensembles; no guarantee. | L (already cited) |
| *new* Ensemble-based segmentation QC in population imaging (MedIA 2026, doi [10.1016/j.media.2026.104351](https://doi.org/10.1016/j.media.2026.104351)) | Pairwise Dice of an ensemble, judged by AURC, with a binary search for accept/reject thresholds over more than 11,000 German National Cohort MRI segmentations. No finite-sample guarantee. | Zenk follow-up: an agreement signal plus a threshold, without a certificate. | L |
| *new* Learning to Abstain (Sanisoglu, Navab, Kim; IEEE Access 14, 2026, doi 10.1109/ACCESS.2026.3669004) | Trained **pixel-level** abstention; Dice reported at several coverage levels. | Pixel-level, trained, no guarantee. | L |
| *new* RBQE, cross-model agreement for polyp segmentation ([2609.10495](https://arxiv.org/abs/2609.10495)) | Agreement Dice between the main model and a referee model, used as a reliability score; retained Dice rises as low-agreement cases are rejected. | Agreement signal; no language; no guarantee. | L |

### 2.4 Language-driven segmentation reliability without a guarantee

| Work | What it does | Overlap | Threat |
|---|---|---|---|
| MedVeriSeg ([2604.10242](https://arxiv.org/abs/2604.10242)) | Training-free rejection of absent-target queries for LISA-like medical segmenters, with hand-set thresholds. | Medical MLLM segmentation reliability. It handles absent targets only and gives no guarantee. Semantic Scholar shows **0 citers**, so it has no follow-up yet. | M (already the #2 closest) |
| *new* **MQ-Auditor / MQA-RefAVS** ([2602.03892](https://arxiv.org/abs/2602.03892)) | An MLLM auditor estimates the IoU of a language-referred audio-visual segmentation mask without ground truth, names the error type and recommends a QC action. | A learned mask-quality estimator for language-referred segmentation. Not medical, no guarantee. A reviewer may ask "why not a learned quality regressor?". Answer: we include EvanySeg / the SAM IoU head as learned-score baselines, and any score plugs into the LTT certificate. | L–M. Cite it. |
| HalluSegBench / RobustSeg ([2506.21546](https://arxiv.org/abs/2506.21546); now *CVPR 2026 Findings*, doi 10.1109/CVPRF71909.2026.00715) | Counterfactual segmentation reasoning: segment in the factual image and abstain in the counterfactual one. Abstention is learned by fine-tuning. | Abstention for reasoning segmentation, natural images, no guarantee. | L. Update the citation to the CVPR Findings version. |
| *new* RS-ReXSeg (IEEE JSTARS 2026, doi [10.1109/JSTARS.2026.3740289](https://doi.org/10.1109/JSTARS.2026.3740289)) | A trained `[REJ]` token for absent targets in language-guided remote-sensing segmentation. | The same idea as SESAME, in a different domain. No guarantee. | L (optional, with SESAME) |
| *new* PROVE ([2610.32440](https://arxiv.org/abs/2610.32440)) | Evidential per-patch Beta posteriors on frozen CLIP for referring-expression grounding maps. Uncertainty supports "selective prediction under abstention" and absence detection. | Selective grounding for relevance maps; no certificate; not medical. | L (optional) |
| DA-CoT ([2610.41618](https://arxiv.org/abs/2610.41618), WACV 2027); *new* DR²Seg ([2601.09981](https://arxiv.org/abs/2601.09981)) | Attention-map entropy (DA-CoT) or answer-token entropy (DR²Seg) used as a difficulty or uncertainty signal inside reasoning segmentation, to decide when to reason or as a training diagnostic. | Entropy signals for reasoning segmentation, used for accuracy rather than abstention. | L |
| uMedGround ([2404.06798](https://arxiv.org/abs/2404.06798), TPAMI 2025) | Uncertainty-aware `<BOX>` token for medical report grounding; heuristic. | Medical MLLM grounding with an uncertainty score, but boxes only and no guarantee. | L |

### 2.5 Uncertainty signals for MLLM coordinate outputs (affects the signal study, not novelty)

| Work | What it does | What to do |
|---|---|---|
| *new* **PACE** ([2609.24277](https://arxiv.org/abs/2609.24277), Li, Wu, Meng; EMNLP 2026) | GUI click coordinates are digit tokens, and higher-place digits decide whether a click lands in the box. Weighting each digit's Shannon entropy by place value (PACE) beats uniform token entropy, and matches or beats K-sample baselines, on AUROC and selective accuracy in one forward pass. Not a guarantee. | **Add PACE as a single-pass signal for MedReasoner's box/point tokens**, next to plain coordinate entropy. If PACE matches K-rollout mask agreement, that is a cheaper recommendation, and our paper should say so rather than be told so. |
| *new* UI-Zoomer ([2604.14113](https://arxiv.org/abs/2604.14113)) | A gate that combines the spatial consensus of sampled boxes with token confidence. Used to trigger zoom, not to abstain. | Optional cite. Supports combining agreement with token confidence. |
| MTLA ([2607.05978](https://arxiv.org/abs/2607.05978)) | Coordinate log-probabilities are "nearly uninformative" for MLLM grounding. | Already cited. PACE partly contradicts it, so cite both and let the data decide. |
| *new* Confident but Unreliable ([2608.02790](https://arxiv.org/abs/2608.02790)) | Verbalised confidence of six VLMs on brain MRI: ECE 0.27–0.40, and 33–46% of answers are high-confidence errors. | Supports the expectation that MedReasoner's self-reported confidence will be a weak signal. Should cite. |

### 2.6 Benchmark correction and contamination (component 1)

| Work | What it does | Overlap | Threat |
|---|---|---|---|
| MedPixel ([2608.09818](https://arxiv.org/abs/2608.09818)) | Reports on U-MRG-14K, with baselines copied from MedReasoner. | Uses the benchmark; no audit. | L |
| *new* **Measuring Pretraining Contamination in Public Medical Vision-Language Benchmarks** ([2606.10066](https://arxiv.org/abs/2606.10066) v2, Xu, Wu, Ryu; Oct 2026) | Contamination audit of SLAKE, PathVQA, VQA-RAD and an OmniMedVQA mirror. Uses image near-neighbour search against PMC-OA and text exchangeability tests. 19.8% of SLAKE images have a close PMC-OA neighbour, read as overlap in image sources (same modality and view, different patients). | The closest **medical VLM contamination-audit** precedent. It covers VQA, not grounding, and pretraining overlap, not train/test volume leakage or wrong targets. | L–M. **Must cite.** Our audit differs in being exact: ID/volume matching plus a target-scaling bug with a closed-form fix. |
| Chen et al. ([2406.16866](https://arxiv.org/abs/2406.16866)), Northcutt et al. ([2103.14749](https://arxiv.org/abs/2103.14749)) | Label-error audits of RefCOCO and of ten classification test sets. | Precedent: corrections rarely re-rank models. | L (already cited) |
| How Do Medical MLLMs Fail? VGMED ([2603.14323](https://arxiv.org/abs/2603.14323), ICLR 2026) | A grounding evaluation set built from more than 40 segmentation datasets; calibrates on COCO to avoid leakage. | Medical grounding evaluation, not U-MRG, no audit. | L (optional) |

---

## 3. Per-seed citing-paper results

**SafeGround** (7 citers on Semantic Scholar, all read). Every citer is about GUI or computer-use agents:
- AdaGround (2610.36874): verifier-gated zoom with abstention
- LEASH (2610.22280): hidden-state uncertainty for weak-to-strong escalation
- **PACE (2609.24277)**: place-aware coordinate entropy
- SeerGuard (2607.15550): world-model safety guard
- Progress Advantage (2606.26080): RL log-ratio as an uncertainty-quantification signal
- **Argus (2606.25760)**
- UI-Zoomer (2604.14113)

None is about segmentation, masks or medicine. PACE and UI-Zoomer affect the signal study (§2.5). Nobody has extended SafeGround to masks.

**MedVeriSeg** (0 citers on Semantic Scholar; 0 on OpenAlex). A web search on its exact title found only aggregator pages. It also surfaced two medical MLLM segmentation papers that mention it:
- EliSeg (2608.07299): report-grounded CXR abnormality segmentation with verified target construction
- MedREAL (2608.26856, ECCV 2026): `[SEG]`-anchored reasoning pooling

Neither gives a guarantee or abstains on valid-but-poor masks.

**MedReasoner** (12 citers, all read). These are the same 12 as on 3 November:
- PACE-MoE, MIRA, MedPixel, EliSeg, MedVol-R1 (MICCAI 2026), MedVeriSeg, CORE-Seg, Hepato-LLaVA (MICCAI 2026), MedSAM-Agent, MediRound, Citrus-V
- an *Information Fusion* survey

Only MedPixel reports U-MRG-14K numbers, and it copies the baselines. None mentions the target scaling, the leakage or the colour.
- The arXiv abstract search for "U-MRG" / "MedReasoner" found nothing further.
- `zzzyzh/U_MRG_6k` is the authors' own smaller variant, not a correction. Whether our audit findings carry over to it was **not checked**.

**Zenk et al.** (Semantic Scholar rate-limited, see §5; OpenAlex 20, all titles read). The relevant citers are all conventional segmentation QC with no language input and no distribution-free certificate:
- SegQC (MedIA 2025)
- Liver cancer segmentator (CMPB 2026): pairwise Dice, AURC
- Ensemble-based QC in population imaging (MedIA 2026): pairwise Dice, AURC, threshold search
- Heteroscedastic-regression QC (ISBI 2026)
- A real-world evaluation of failure detection for liver CT (LNCS 2026)
- Label-free threshold selection for liver CT OOD detection (medRxiv 2026): cut-offs from a fitted log-t null, which is parametric and not distribution-free
- Multimodal vs unimodal uncertainty under shift (CVIU 2025)
- Failure detection in biomedical image classification (medRxiv 2026)

**Conformal Alignment** (75 citers, all titles read; 11 flagged and read). All are text LLM, recommendation, ranking or method papers. None involves segmentation or grounding. Useful for the method section:
- Certified by Abstention (2610.09541)
- When Can CRC Certify LLM Outputs? (2606.29054)
- CIC (2607.04430 / *Stats* 2026)
- JECS joint decontamination (2605.21543)
- StratCP, "Error-Controlled Decision Policies for Medical Foundation Models" (medRxiv 2026): already cited as "Act or Defer"
- Unanimously Wrong (2610.07570): already cited

**"Adapt or Calibrate?"** (3 citers, all read):
- PathJev (2610.32478): decision-native pathology VLM
- Confident but Unreliable (2608.02790)
- ReLope (2603.24787): MLLM routing probe

None is about segmentation.

**Seg-Zero** (261 citers). Of these, 42 were flagged and read, as described in §1.1. All abstention found among Seg-Zero citers is *learned* rejection of absent targets, judged by accuracy and without a certificate:
- HalluSegBench / RobustSeg
- CFCamo (2606.11231): counterfactual detect-or-abstain for camouflaged objects, RL-trained
- Rex-Thinker (2506.04034): abstains when no object matches
- AgroGround (2610.04425): abstains on healthy images
- XFlow (2609.34513): lesion-absent decision in CXR

Medical reasoning-segmentation citers report no uncertainty guarantee:
- CORE-Seg, MedSAM-Agent, MedREAL, XFlow, SIRA, the surgical video reasoning segmentation paper, PACE-MoE, MedReason-R1, SAMPO-Path

**LISA** (1,122 citers on Semantic Scholar; 461 on OpenAlex). After the LISA filter, 201 Semantic Scholar titles and 95 OpenAlex titles were flagged and read. The two lists overlap heavily. Lines that matched only the noisy "CT" pattern (words ending in "-ct") were dropped from the Semantic Scholar list before reading.

The guarantee filter flagged 6 papers, all false positives:
- abstention trained into the model: AgroGround, CFCamo, AgroVG (2605.22034), HalluSegBench
- "board-certified radiologists": PRS-Med
- "FDR" meaning forgery detection and reasoning: 2503.21210

Abstracts were read for every remaining rejection, verification or uncertainty hit and every medical-grounding hit. Nothing gives a guarantee, and none re-evaluates U-MRG-14K. Hits checked that are not threats:
- LOCUS (2610.35053): draft-and-verify coordinate tokens, for accuracy and speed
- Kev-Bio (2611.03360): spatial probability maps for ultrasound calipers
- UltraG-Bench (2609.30928): an ultrasound pixel-grounding benchmark built from 40 public datasets; no leakage audit reported
- SAM Meets VLM (2609.37283)
- R2SM (2506.01795): "selective masks" means choosing between amodal and modal masks

Relevant non-guarantee items:
- HalluSegBench (CVPR 2026 Findings)
- RS-ReXSeg (JSTARS 2026)
- uMedGround (TPAMI 2025)
- MediSee (ACM MM 2025): one of MedVeriSeg's base models
- MRSeg3D (perturbation-resilient 3D medical reasoning segmentation; abstract not available, but the title claims robustness, not a guarantee)
- MedReasonSeg, MedFuse-Seg, R1Seg-3D, MTurn-Seg
- "Medical Referring Image Segmentation via Next-Token Mask Prediction" (TMI 2026)
- "From Image to Pixels: Towards Fine-Grained Medical VLMs" (TPAMI 2026; MedPLIB journal version)
- "Ask Before You Look" (MedIA 2026)

---

## 4. Citations the paper must add (beyond `novelty.md`)

**Must add:**
1. **PACE** ([2609.24277](https://arxiv.org/abs/2609.24277), EMNLP 2026). Also add it as a signal (place-weighted coordinate-digit entropy) for MedReasoner's box/point tokens.
2. **Soft Dice Confidence** ([2402.10665](https://arxiv.org/abs/2402.10665); *Machine Learning* 2026). This is the prior work on image-level selective segmentation scored by Dice. Add SDC on the SAM/MedSAM2 probability map as a signal.
3. **Measuring Pretraining Contamination in Public Medical VL Benchmarks** ([2606.10066](https://arxiv.org/abs/2606.10066)). This is the contamination-audit precedent for component (1).
4. **Surrogate Uncertainty for Black-box Visual Grounding** ([2610.39798](https://arxiv.org/abs/2610.39798)). It is conformal grounding at object level. Cite it next to SafeGround so that the "first conformal grounding" claim is clearly avoided. Our claim is about **masks**.

**Should add:**
5. **MQ-Auditor / MQA-RefAVS** ([2602.03892](https://arxiv.org/abs/2602.03892)): a learned GT-free mask-quality estimator for language-referred segmentation.
6. **Fixed-sequence confidence-interval calibration (CIC)**:
   - Preprint: Dong & Shinnou, [2607.04430](https://arxiv.org/abs/2607.04430).
   - Journal version: Dong, Hao & Shinnou, *Stats* 9(5):109, 2026, doi [10.3390/stats9050109](https://doi.org/10.3390/stats9050109). Authors checked on Crossref.
   - It is the same fixed-sequence Clopper–Pearson / Hoeffding selective-risk recipe we plan to use, applied to LLM QA. Cite it with LTT in the method section. It also strengthens the point that the statistics are not our contribution.
7. **"Does Marginal Coverage Guarantee Class-Conditional Safety for Zero-Shot VLMs Under Shift?"** ([2608.19376](https://arxiv.org/abs/2608.19376), UNCV @ ECCV 2026). It shows marginal conformal coverage hides class-tail collapse under shift, and that Mondrian calibration does not transfer. This is a VLM-side precedent for our pooled-vs-Mondrian and shift results.
8. **Confident but Unreliable** ([2608.02790](https://arxiv.org/abs/2608.02790)): verbalised confidence of medical VLMs.
9. **Update** HalluSegBench / RobustSeg (2506.21546) to its CVPR 2026 Findings version.
10. **Certified by Abstention** ([2610.09541](https://arxiv.org/abs/2610.09541), Conformal Alignment citer). It covers distribution-free selective certificates for CoT verifiers at calibration budgets of "tens to a few hundred" labelled items.
    - Main point ("validity by abstention"): a certificate that rarely fires is valid, yet bounds the failure of an issued certificate only by δ/P_fire.
    - It also proposes a floor-started fixed-sequence procedure.
    - This applies directly to our small per-modality cells (OCT 17, mammography 23). Report P_fire per modality, and cite this paper when explaining "uncertifiable at n".
11. **When Can CRC Certify LLM Outputs?** ([2606.29054](https://arxiv.org/abs/2606.29054)). Its closed-form feasibility frontier says that if base risk μ > α, any distribution-free method must abstain on at least (μ−α)/(M−α) of inputs.
    - Use it to state, per modality, the minimum abstention any method would need, given the observed P(Dice < τ).
    - This separates "the signal is weak" from "the target is infeasible".
12. **Provable Joint Decontamination for Benchmarking Multiple LLMs** ([2605.21543](https://arxiv.org/abs/2605.21543)). This is conformal selection of a decontaminated benchmark that is shared across several models, which is our "shared strict clean subset" problem. It uses membership-inference scores for text LLMs.
    - Cite it in component (1).
    - Our subsets come from exact ID, volume and image matching against known training lists, so they need no statistical selection. Say so.

**Optional:** Ensemble-based QC in population imaging (MedIA 2026), CORA, PROVE, RS-ReXSeg, UI-Zoomer, DR²Seg, RBQE and Learning to Abstain.

---

## 5. What this scan could not rule out

- **LISA's full citer list.** Semantic Scholar returned 1,122 citing records, but its citation-count call was rate-limited every time, so we cannot confirm the list is complete. Google Scholar usually lists more for LISA, especially workshop papers and non-English venues. About 8% of the returned records have no abstract, and those were screened on title only.
- **Zenk et al. on Semantic Scholar.** ZENK_GAP
- **Google Scholar "cited by"** was not reachable: the first request hit the robot check. Google Scholar indexes more arXiv preprints and workshop papers than OpenAlex. Re-run "cited by" on SafeGround, MedVeriSeg, LISA and Seg-Zero by hand, in a browser, before submission.
- **Venues without arXiv versions.** MICCAI/UNSURE 2026 workshop papers and ISBI/MIDL papers without arXiv versions are only partly indexed. The UNSURE 2026 accepted-paper list was still not found online.
- **Abstract-only screening.** A paper that gives a guarantee only in its body or appendix, while its abstract talks about "reliability" or "trustworthiness", would be missed by the regex. The hand reading of every medical, uncertainty and rejection title reduces this risk but does not remove it.
- **"OPEN" means not found, not proven unpublished.** Preprints can appear any day. Repeat this scan (scripts in §6) in the week before submission.

---

## 6. Reproducibility

All paths are under `/private/tmp/claude-501/-Users-yamanalrifai/45c5415f-bd3f-4df1-86cd-1f5f57bff0c3/scratchpad/build/competitors/`.

**Scripts** (in `scripts/`, run with `python3 -I`):
- `s2_citers.py`: Semantic Scholar citations with abstracts, polite backoff.
- `oa_citers.py`: OpenAlex `filter=cites:`, page-number paging.
- `screen.py`: the regex screens in §1.1.
- `arxiv_search.py` and `arxiv_abs.py`: arXiv export API.

**Raw data** (in `dl/`):
- `s2_arXiv_*.json` and `s2_status.txt`
- `oa_*.json`
- `oc/*.json`
- `arxiv_q*.txt` / `.xml`
- `abs*.xml`
- `gh_medreasoner_issues.json`
