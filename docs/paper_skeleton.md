# Paper skeleton (MICCAI, LNCS, 8 pages + references)

Status: outline written 2026-11-04, before any GPU result; updated the same day at plan freeze (v1.0). All numbers in brackets are placeholders that the frozen analysis (`docs/analysis_plan.md`) fills in. Citation keys refer to `docs/references.bib`.

**Which paper gets written is decided by the pre-registered decision tree** (plan §14.1), from the primary endpoint C̄ (mean certified coverage over 200 splits) and f₊ (fraction of splits that certify anything):

| Branch | Condition | Framing | Title |
|---|---|---|---|
| A | C̄ ≥ 0.10 and f₊ ≥ 0.50 | "Reliable grounding is achievable at X% coverage" | 1 |
| B | C̄ ≥ 0.02 and f₊ ≥ 0.50, not A | "Certifiable, but only for a small fraction of queries" | 2 |
| C | otherwise (vacuous) | "Current medical reasoning grounders cannot be certified at clinically useful levels with the data available — here is what it would take" | 2, or the UNSURE/MIDL framing at the end |

At the planning signal strength (AUROC 0.80) the power analysis gives P(A) = 0.07, P(B) = 0.26, P(C) = 0.68 (`docs/power/outputs/decision_tree_summary.md` Table L). Write sections 4–5 so that the branch-C version is the default and branch A is the upgrade.

**Working titles**
1. *Certified Selective Grounding: Distribution-Free Guarantees on Mask Quality for Language-Driven Medical Segmentation*
2. *When Can a Medical Reasoning Grounder Be Trusted? Leakage-Free Re-evaluation and Certified Abstention on U-MRG-14K*

**Page budget (8 pages):**

| Section | Pages |
|---|---|
| Abstract | 0.25 |
| 1 Introduction | 0.9 |
| 2 Related work | 0.6 |
| 3 Corrected benchmark | 1.1 |
| 4 Certified selective grounding | 1.6 |
| 5 Experiments and results | 2.8 |
| 6 Discussion and threats | 0.55 |
| 7 Conclusion | 0.2 |

**Anonymity:** double-blind. The audit cites the public GitHub issue (`medreasoner_issue4`) as a third-party sighting; our corrected-target release is linked only after review.

---

## Abstract (template, ~200 words)

> Language-driven medical segmentation turns an implicit clinical question into a mask. Its errors are silent. We study when such a system can be trusted.
>
> First, we audit U-MRG-14K, the benchmark of the reasoning grounder MedReasoner:
> - 26.1% of test box/point targets are mis-scaled;
> - 30.6% of test items share a volume, patient or video with the training split (29.7% if consecutive colonoscopy frames are treated as independent images);
> - all images are greyscale.
>
> We re-evaluate MedReasoner, MedPLIB and LISA on corrected targets and on a leakage-free subset. [Rankings change / MedReasoner's lead shrinks by X / rankings are stable.]
>
> Second, we ask whether a distribution-free selective guarantee on mask quality — among answered queries, P(Dice < 0.5) ≤ 0.2, with 90% confidence — can be certified with Learn-then-Test at the patient/volume level on leakage-free data.
> - *[Branch A]* The certified threshold answers [X]% of new-patient queries (realised selective risk [Y]) and holds in [Z]% of 200 volume-level splits.
> - *[Branch B]* It can, but only for [X]% of queries; the certifiable frontier shows that [τ, α] is reachable at [c]% coverage.
> - *[Branch C]* With [n] leakage-free calibration volumes it cannot: no useful coverage is certifiable at that tolerance. We map the tolerances that *are* certifiable (e.g. P(Dice < [τ]) ≤ [α] at [c]% coverage) and show that certifying the target would need [signal AUROC ≥ … / ≥ … calibration volumes]. [In all branches: weaker guarantees (joint-risk or FDR control) answer [c′]% but promise less.]
>
> Third, we compare five abstention signals, including a single-pass place-weighted coordinate entropy. Agreement of masks from K = 8 sampled reasoning chains [certifies the most coverage / does not beat X]. A pooled calibration across ten modalities hides per-modality violations in [cells], and the guarantee [does/does not] transfer across modalities or across finding/anatomy categories.
>
> Code, corrected targets and contamination flags are released.

---

## Key claims (state conditionally until results exist)

| ID | Claim (strongest supportable form) | Evidence | Condition for making it |
|---|---|---|---|
| C1 | U-MRG-14K's released targets are mis-scaled on 26.1% of test items by a deterministic (1024/W, 1024/H) rule. 30.6% of test items share a volume, patient or video with U-MRG train (29.7% with image-level grouping of colonoscopy frames), and 37.5% of test items (37.3% with image-level grouping) share a volume, patient or image with MedPLIB's training data (128 exact images). | Audit (already established) plus rule V (plan §2.3) | Always (data facts). Report the authors' response if any. |
| C2 | After removing leakage, [the ranking of X and Y reverses / MedReasoner's lead shrinks from A to B / rankings and gaps are stable]. | H2 | Headline wording only if the H2 rule says "headline". Otherwise this becomes an erratum paragraph. |
| C3 | **The first distribution-free selective guarantee on mask quality for language-driven (MLLM / reasoner→SAM) medical segmentation**, certified at the patient/volume level on a target-corrected, leakage-free U-MRG-14K (novelty.md §6; competitors.md finds no competitor). Conformal grounding exists at object-selection level \cite{zhang2026surrogate} and for GUI clicks \cite{wang2026safeground}; our claim is about **masks**. | §10, H3 | The validity claim holds by construction plus H3. Branch A: "useful at X% coverage". Branches B/C: "we certify the frontier of what is certifiable, and show what the target tolerance would need" (plan §14.1). |
| C4 | [S_agree] is the signal that makes the guarantee non-vacuous [or: a single-pass place-weighted coordinate entropy (PACE) matches K = 8 chains]; the segmenter's predicted IoU helps only when the segmenter is frozen. | H4, H7 | Only the parts whose hypotheses are supported. |
| C5 | Pooled calibration across modalities hides per-modality violations; modality-conditional calibration repairs them where n allows. Guarantees do not transfer across modalities, or across the dataset authors' own super-category split (U-MRG-6K), without recalibration. | H5, H6, H6c | Supported parts only; anticipated in the literature \cite{sharma2026marginal}, so framed as an audit finding, not a headline. H5/H6 detect only large violations (plan §11.3). |

**Claims to avoid** (novelty.md §6):
- "first conformal method for segmentation";
- "first selective guarantee for MLLMs or VLM grounding";
- "first risk–coverage evaluation of segmentation failure";
- "first to show pooled conformal fails per group";
- "first to reject queries for medical MLLM segmenters";
- "first to sample multiple masks for uncertainty";
- "first conformal grounding" \cite{zhang2026surrogate};
- "first selective segmentation scored by Dice" \cite{borges2026sdc};
- "first contamination audit of a medical VL benchmark" \cite{xu2026pretrainingcontamination}.

---

## 1. Introduction (0.9 p)

- **P1, problem.**
  - Implicit-query grounding: MedReasoner \cite{yan2026medreasoner}, MedPLIB \cite{huang2025medplib}, LISA \cite{lai2024lisa}, Citrus-V \cite{wang2025citrusv}.
  - These systems always return a mask, and a wrong-structure mask looks as confident as a right one.
  - Clinical use needs either a mask whose quality is bounded, or an abstention.
- **P2, why existing evaluation cannot answer this.**
  - Benchmark scores are means on test sets that may share patients with training data.
  - Uncertainty work on such models has hand-set thresholds \cite{tong2026medveriseg} or no guarantee.
  - Guarantees exist for conventional segmenters' Dice ranges \cite{wundram2024conformal,cosarinsky2026conficrca}, for GUI click grounding \cite{wang2026safeground}, and for medical VQA answers \cite{khanmohammadi2026adapt}, but not for masks from language-driven segmenters.
- **P3, what we do.** Three steps, each making the next one valid:
  - (i) correct the benchmark and define leakage-free subsets, since a guarantee calibrated on leaked volumes does not transfer to new patients;
  - (ii) certify P(Dice < τ | answered) ≤ α with LTT \cite{angelopoulos2025ltt} at the volume level;
  - (iii) ask which signal and which calibration grouping make the guarantee useful.
- **P4, contributions** (bulleted, ≤ 4 lines each): C1–C5 as supported. One sentence on what was negative, if anything was.

## 2. Related work (0.6 p; four compact paragraphs)

- **Language-driven medical segmentation and its benchmarks.**
  - Reasoner→frozen-segmenter pipelines: MedReasoner \cite{yan2026medreasoner}, built on Lingshu \cite{xu2025lingshu} and MedSAM2 \cite{ma2025medsam2}, following Seg-Zero \cite{liu2025segzero}.
  - End-to-end `<SEG>` models: LISA \cite{lai2024lisa}, MedPLIB \cite{huang2025medplib}, Citrus-V \cite{wang2025citrusv}, UniBiomed \cite{wu2025unibiomed}, MedPixel \cite{yang2026medpixel}, and the pathology-specific PathChat-SegR1 \cite{liu2026pathchatsegr1}; referring surgical-instrument segmentation from motion \cite{wei2026surgref}. All are evaluated by mean Dice only, with no per-query reliability.
  - Text-prompted specialists: BiomedParse \cite{zhao2025biomedparse}.
  - Source corpora: SA-Med2D-20M \cite{ye2023samed2d}, IMIS-Bench \cite{cheng2025imis}, BiomedParseData \cite{biomedparsedata_hf}.
  - Audits of grounding/test sets show that label errors usually shift scores uniformly rather than re-rank \cite{chen2025revisiting,northcutt2021pervasive}. We test whether *leakage*, unlike label noise, re-ranks. The scaling bug was independently sighted in \cite{medreasoner_issue4}.
  - Contamination audits of medical VL benchmarks measure *pretraining* overlap by near-neighbour search \cite{xu2026pretrainingcontamination}; conformal selection can build a decontaminated benchmark shared by several models from membership-inference scores \cite{liu2026jointdecontam}. Our audit is exact instead: ID, volume and image matching against known training lists, so the shared clean subset needs no statistical selection.
- **Distribution-free risk control and selective prediction.**
  - Methods: split conformal \cite{angelopoulos2023gentle}, RCPS \cite{bates2021rcps}, CRC \cite{angelopoulos2024crc}, LTT \cite{angelopoulos2025ltt}, selective classification \cite{geifman2017selective}, conformal abstention \cite{abbasiyadkori2024abstention}, Conformal Alignment \cite{gui2024conformalalignment}, SCRC \cite{xu2025scrc}, SCoRE \cite{bai2026score}.
  - We use LTT's exact-binomial, fixed-sequence form \cite{clopper1934,westfall2001fixedsequence}, because the conditional selective risk is a ratio that CRC does not control. The same fixed-sequence Clopper–Pearson recipe has been used for LLM QA \cite{dong2026cic}; the statistics are not our contribution.
  - Feasibility: if the base risk exceeds α, any distribution-free method must abstain on at least (μ − α)/(1 − α) of inputs \cite{kotte2026crccertify}, and a certificate that rarely fires bounds an issued certificate's failure only by δ/P_fire \cite{balaji2026certified}. We report both per modality.
- **Quality control and failure detection for segmentation.**
  - Pixel/mask-set conformal methods \cite{mossina2024conformal,brunekreef2024kandinsky}.
  - Dice-range guarantees \cite{wundram2024conformal,cosarinsky2026conficrca}.
  - Failure-detection benchmarking, where ensemble pairwise Dice is the best detector and risk–coverage the right protocol \cite{zenk2025failure}.
  - Image-level selective segmentation with Dice as the target, via the Soft Dice Confidence estimator, without a finite-sample guarantee \cite{borges2026sdc}; we use SDC as a secondary signal.
  - Prompt-perturbation uncertainty for SAM \cite{deng2023samu}; a learned reference-free mask-quality auditor for language-referred audio-visual segmentation \cite{zhou2026mqauditor}. Any such score plugs into our certificate.
  - None of these covers a language-driven segmenter with a guarantee. Our K-chain agreement is the reasoning analogue of \cite{zenk2025failure}.
- **Uncertainty and guarantees for MLLM grounding; group-conditional validity.**
  - Grounding uncertainty and guarantees: SafeGround \cite{wang2026safeground}, conformal object-level grounding with a black-box surrogate \cite{zhang2026surrogate}, Argus \cite{kumar2026argus}, TRON \cite{wang2025tron}, Look-Again \cite{xu2026lookagain}, CounterVHD \cite{song2026countervhd}, MTLA \cite{shalam2026mtla}, Unanimously Wrong \cite{wang2026unanimously}, DualRead \cite{xie2026dualread}, Adapt-or-Calibrate \cite{khanmohammadi2026adapt}.
  - Coordinate-token confidence: place-weighted digit entropy (PACE) beats uniform token entropy and K-sample baselines for GUI clicks \cite{li2026pace}, partly contradicting MTLA's finding that coordinate log-probs are nearly uninformative \cite{shalam2026mtla}; we test it on medical boxes and points. Verbalised confidence of medical VLMs is poorly calibrated \cite{sabbaghziarani2026confident}, which is why we do not elicit it.
  - Medical MLLM query verification: MedVeriSeg \cite{tong2026medveriseg}.
  - Group-conditional and shift-robust calibration: Mondrian \cite{vovk2005algorithmic}, site-conditional CRC \cite{shahid2026sitecrc}, per-organ risk control under shift \cite{adhikary2026perorgan}, hierarchical CRC \cite{salem2026hgcrc}, Mondrian-LTT under clustering \cite{gurram2026mondrianltt}, surgical failure monitoring \cite{pham2026tcsr}, modality-pattern validity \cite{baghi2026routecert}, macro-Mondrian CRC \cite{combes2026macromondrian}, and marginal coverage hiding class-tail collapse in zero-shot VLMs under shift \cite{sharma2026marginal}.
  - Our difference: masks rather than clicks or answers; imaging modality as the group; a volume-clustered exchangeable unit.

## 3. A corrected, leakage-aware U-MRG-14K (1.1 p)

- **3.1 Target scaling.**
  - The rule released = correct × (1024/W, 1024/H), with the census (647/2,480) and its family breakdown.
  - The fix: released box and points divided by the exact rule factor, rounded half-up to the release's integer grid (`benchmark/items.jsonl` `gt_box`/`gt_points`); 1,294/1,294 corrected points land on the mask. Correctly-scaled items keep their released targets. The mask's tight box is used only for the MedSAM2 oracle.
  - Which metrics change: IoU/pDice and the RL reward, but not Dice for fixed predictions.
  - pDice as MedReasoner's code computes it is 2 × disc IoU (range [0, 2]), not the disc Dice the paper defines. Table 2 reports the upstream value for comparability, the supplement the paper-definition value 2p/(2 + p).
- **3.2 Leakage and clean subsets.**
  - Volume/patient/video parsing, with consecutive colonoscopy frames grouped by video (rule V: all 20 CVC-ClinicDB test frames lie 1–8 frames from a U-MRG training frame).
  - Leakage per model: U-MRG train 759 items (737 with image-level grouping); MeCoVQA 931 items (926; 128 exact images); BiomedParse split verified.
  - The shared strict clean subset (769 items / 344 volumes; 774 / 349 with image-level grouping); Citrus-V is undeterminable.
- **3.3 Greyscale.** All 2,480 images are R = G = B. The grey pipeline was recovered exactly (truncating ITU-R 601 luma at 1024², then bicubic to 840; ≥ 99.95% of pixels reproduced). Colour is restorable for 351 of 496 colour-modality items without login (EndoVis has no source); the authors' own colour images ship, R↔B-swapped, in U-MRG-6K.
- **Data statement.** `items.jsonl` redistributes item IDs, the clinical question text and target coordinates (plus derived flags), not images or masks, under CC BY-NC-SA 4.0 with attribution to U-MRG-14K and its sources. Restored colour images are not redistributed; a script and manifest are.
- **Table 1 (placeholder) — Audit summary.**
  - Rows: CT, MRI, X-ray, endoscopy, pathology, ultrasound, fundus, dermoscopy, mammography, OCT, All.
  - Columns: items; volume groups; mis-scaled n (%); leaked into U-MRG train n (%); MeCoVQA same-volume n (%) [exact image n]; in shared strict clean n / groups.
  - Source: flags CSV (already computed).

## 4. Certified selective grounding (1.6 p)

- **4.1 Setup.** Query x → greedy chain → (box, 2 points) → MedSAM2 → mask M_0. Error e = 1{Dice(M_0, G) < τ}. Abstention rule g_λ(x) = 1{M_0 ≠ ∅, S(x) ≥ λ}. Target: P(R(λ̂) ≤ α) ≥ 1 − δ with R(λ) = P(e = 1 | g_λ = 1).
- **4.2 Exchangeable unit.**
  - Volumes are exchangeable; items within a volume are not.
  - One item per calibration volume; volume-disjoint 50/50 splits stratified by modality cell.
  - The guarantee is for a new patient's query.
  - One sentence on why leakage invalidates calibration on the original split (forward reference to H6b).
- **4.3 Learn-then-Test with exact binomial p-values.**
  - Coverage grid from label-free deployment scores; p_j = BinomCDF(k_j; n_j, α).
  - Fixed sequence on that fixed grid, from a start point set only by n and m0 = ⌈ln δ / ln(1 − α)⌉ (first c with c·n ≥ 1.5·m0).
  - One-line validity argument: a fixed ordering needs no monotonicity of the selective risk. A box gives the procedure in 6 lines.
  - Certified risk at fixed coverage (simultaneous Clopper–Pearson bounds), and its extension over τ — the certified-coverage frontier — as the always-informative companions.
  - What weaker guarantees buy (joint risk via CRC, batch FDR via Conformal Alignment), with their semantics stated.
- **4.4 Abstention signals.** S_agree (mean Dice between M_0 and the masks of K = 8 sampled chains), S_conf (geometric-mean token probability), S_ent (top-20 entropy of coordinate tokens, uniform weights), S_pace (the same entropies weighted by digit place value \cite{li2026pace}; one forward pass), S_iou (MedSAM2 predicted IoU); S_sdc (Soft Dice Confidence \cite{borges2026sdc}) as a secondary.
- **4.5 Modality-conditional calibration and shift.** Mondrian over 6 cells (why 6: cell sizes), leave-one-cell-out, the dataset authors' own super-category split (U-MRG-6K's five super-categories → the other ten; no extra data), and the uncertifiable-cell rule.
- **Fig. 1 (placeholder) — Pipeline**, single column. Image + implicit question → reasoner (greedy + K = 8 chains) → MedSAM2 masks → S_agree → LTT threshold λ̂ → answer or abstain. Inset: the calibration unit (one slice per volume).

## 5. Experiments and results (2.8 p)

- **5.1 Setup (0.4 p).**
  - Models and roles (MedReasoner-Soft primary; Hard; MedPLIB; LISA; [Citrus-V]; MedSAM2 oracle; BiomedParse oracle-text).
  - Prompts and decoding, one sentence each (full text in the supplement).
  - Reproduction of the paper's 37.78 Dice ([our value]).
  - (τ, α, δ) = (0.5, 0.2, 0.1) and why, citing the power analysis. At the planning point (≈ 55% base error rate, signal AUROC 0.80, 299 leakage-free calibration volumes) no α ≤ 0.2 met the pre-registered selection rule (expected certified coverage ≥ 0.15 and P[coverage > 0] ≥ 0.90). α = 0.1 would certify nothing in 98% of calibration draws there, and reaches an expected coverage of only 0.09 even at AUROC 0.90 (power Table A1). α = 0.2, the largest tolerance we call reliable, needs AUROC of about 0.85 to be non-vacuous. The decision tree was fixed before inference.
- **5.2 Does correcting the benchmark change conclusions? (0.7 p)**
  - **Table 2 (placeholder) — Re-evaluation.**
    - Rows: MedReasoner-Soft, MedReasoner-Hard, MedPLIB, LISA, [Citrus-V]; then reference rows MedSAM2 + GT box (oracle) and BiomedParse + GT text (covered subset only, with n).
    - Columns: Dice full; Dice shared-clean; Δ (clean − full); IoU released → corrected (full); pDice released → corrected (upstream definition, 2 × disc IoU); failure rate (%).
    - Cells: mean × 100 [95% volume-cluster bootstrap CI].
    - Footer: Kendall τ_b (full vs clean) [CI]; H2 verdict on the raw and the within-cell (re-weighted) contrast.
  - Text: H1 result (β̂ [CI] on leakage-clean vs leaked mis-scaled items: did MedReasoner learn the rule, or reproduce training targets?) in two sentences, with details in the supplement.
- **5.3 Is the guarantee valid and useful? (0.7 p)**
  - **Fig. 2 (placeholder)**, double column, 2 panels. Content depends on the branch.
    - Branch A: (a) empirical selective risk vs coverage on deployment halves (median over 200 splits, band = 10–90%) for the five signals, with the simultaneous certified upper bounds U_c as markers, the α = 0.2 line, and the certified operating point; (b) distribution over splits of the realised risk at λ̂ for S_agree (violin), with v̂ annotated.
    - Branches B/C: (a) the certified-coverage frontier: certified α against coverage, one curve per τ ∈ {0.1, 0.3, 0.5, 0.7}, simultaneously valid; (b) what weaker guarantees answer (CRC joint risk, Conformal Alignment FDR) next to their random-signal baselines.
  - Text: certified coverage [X] (fraction of splits non-vacuous [Y]); realised risk [Z]; v̂ [W] (H3); H3b (item-level calibration inflates violations to [V]). Branches B/C add "what it would take": empirical ceiling, calibration volumes needed, signal AUROC needed (plan §14.3).
- **5.4 Which signal? (0.5 p)**
  - **Table 3 (placeholder) — Signals** (MedReasoner-Soft, clean_MedReasoner, pooled).
    - Rows: S_agree, S_conf, S_ent, S_pace, S_iou; S_sdc below a rule (secondary, not in the Holm family).
    - Columns: AUROC (Dice ≥ 0.5) [CI]; AURC (1 − Dice); certified coverage at (0.5, 0.2, 0.1) [CI]; U at 20% coverage [CI]; Δ coverage vs S_agree with Holm-adjusted p.
    - Footer: unanimously-wrong rate (all 8 chains agree, Dice < 0.5): [X]%.
  - Text: H7, the AUROC of the segmenter's predicted IoU for MedReasoner vs MedPLIB/LISA, one sentence plus numbers.
- **5.5 Does it hold per modality? (0.5 p)**
  - **Fig. 3 (placeholder) — Per-modality validity**, single column.
    - x = 6 group6 cells.
    - y = realised selective risk at the pooled threshold, Mondrian threshold and LOCO threshold (mean over splits, 95% bootstrap CI), with the α line.
    - Uncertifiable cells hatched and annotated with n_cal.
  - Text: H5 and H6 verdicts; which cells are uncertifiable and why (n), with P_fire and the minimum abstention (μ − α)/(1 − α) per cell; H6c (calibrating on U-MRG-6K's five super-categories, deploying on the other ten: excess risk [X], MRI-only [Y]); H6b (leaked-volume calibration under-estimates risk on new patients by [X]).

## 6. Discussion and threats to validity (0.55 p)

- **What the guarantee is and is not.** Marginal over volumes, not conditional on a patient or structure. Conditional on the decoding configuration and the grey images. It covers valid queries only (every U-MRG query has a target), so absent-target queries are MedVeriSeg's problem.
- **Construct validity.** τ = 0.5 targets grounding failure, not contour accuracy. Results at τ = 0.3/0.7 are in the supplement.
- **Internal validity: contamination flags are incomplete.**
  - Segmenter corpora (MedSAM2, SAM-Med2D) are not audited.
  - 202 BiomedParse-family items have an unverifiable split.
  - Cross-family slice matching is assumed.
  - Lingshu's image-level exposure is handled by exclusion.
  - Citrus-V [excluded / included because …].
- **External validity.**
  - One benchmark.
  - 2-D slices from 3-D volumes; 2-D colonoscopy sources without a video key (Kvasir-SEG, NeoPolyp, part of PolypGen) may still hide video-level leakage (S-video sensitivity).
  - Grey images disadvantage colour-trained models (secondary colour analysis on [162] shared-clean restorable items).
  - Modality cells pool heterogeneous sources; the U-MRG-6K super-category split is confounded with modality.
- **Statistical.**
  - Exchangeability of volumes, which public datasets do not guarantee for future sites (hence H6).
  - One item per volume discards data but buys validity (H3b).
  - Finite-sample validity is over calibration draws, not per split.
  - Multiplicity is handled within hypotheses (Holm), not across.
- **Reproducibility.** vLLM nondeterminism, untempered log-probs from top-20 (truncated entropy), and the generation-config override. All configs and hashes are released.
- **Pre-registration.** Plan frozen before inference; deviations listed in an appendix.

## 7. Conclusion (0.2 p)
One paragraph: the corrected benchmark and its flags; the certified tolerance; the signal; the modality caveat; what would make certification cheaper (more held-out volumes per modality, stronger signals).

## Supplement (outline)
- **S1:** full prompts and decoding.
- **S2:** H1 details.
- **S3:** secondary (τ, α, δ) grid.
- **S4:** power analysis (Tables A–O: `power_summary.md` A–H, `validity_summary.md` I–K, `decision_tree_summary.md` L–O; cell sizes and m0 from `cell_counts.md`).
- **S5:** H3b, H6b and H7 tables.
- **S6:** per-model leakage benefit.
- **S7:** sensitivity analyses (volume-weighted means, clipped boxes, MedPLIB threshold 0.5 (0.1 is upstream's and our main rule), MedPLIB no-`<SEG>` fallback scored as no mask, always-answer convention, S-video, audit grouping, unstratified splits, `rgcal`-default certificate under the monotone-risk assumption, leaky full-test calibration).
- **S8:** colour analysis: paired Dice (colour − grey) per model on the 162 shared-clean restorable items and on all 351 restorable items; EndoVis (110) excluded; per-item acceptance against the recovered grey pipeline.
- **S9:** contamination-flag definitions, including rule V.
- **S10:** paper-definition pDice (disc Dice) for Table 2.
- **S11:** the certified-coverage frontier (if not in the main text), the guarantees with other semantics, and "what it would take".
- **S12:** H6c companions (reverse direction, MRI only, shared-clean, full).

---

## Pre-submission to-do (literature)
- Three surveys could not be read in full because their hosts block automated access (`docs/checks/competitors_scholar_addendum.md`): *Text-Guided Medical Image Segmentation: A Survey* (SSRN 7249378), *Towards Autonomous Decision-Making: A Survey of Multimodal Medical Reasoning* (SSRN 6732520), and *A Survey of LLM Reasoning in Healthcare and Medicine* (TechRxiv; *Information Fusion* 2027). Download the PDFs by hand and check them for U-MRG-14K numbers or reliability claims before citing; they are not in `references.bib`.
- Re-run the competitor scans in the week before submission, and Google Scholar "cited by" on SafeGround, MedVeriSeg, LISA and Seg-Zero by hand (`docs/checks/competitors.md` §5).
- Optional citations not yet in the bib: HalluSegBench (CVPR 2026 Findings version), CORA, PROVE, RS-ReXSeg, UI-Zoomer, DR²Seg, RBQE, Learning to Abstain, ensemble QC in population imaging.

---

## Alternative framing: MIDL (short paper) or MICCAI UNSURE workshop

For UNSURE, lead with uncertainty, not the benchmark. *"When can a language-driven medical segmenter abstain with a guarantee?"*
- **Core:** a volume-level LTT certificate for P(Dice < τ | answered), the five-signal comparison (S_agree against four comparators, H4) judged by certified coverage rather than AUROC, and the pooled-vs-Mondrian/LOCO analysis across six modality cells.
- **Data:** the U-MRG audit becomes one paragraph plus a table that makes the leakage-free calibration set possible.
- **Negative results:** this framing tolerates them, and it is the default for branch C of the decision tree. If the primary is vacuous, the contribution becomes the certified-coverage frontier (simultaneous bounds over τ and coverage, plan §10.8a), with the unanimously-wrong rate, the power analysis and the "what it would take" analysis explaining why, and the weaker guarantees (joint risk, FDR) shown with their semantics. That is a useful warning for the many reasoning-grounding papers that report only mean Dice.
- **MIDL short paper (4 pages):** keep only Fig. 2, Table 3 and the H3/H5 verdicts.
