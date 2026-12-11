# Addendum: Google Scholar citers of MedReasoner missed by the competitor scan

Checked 4 November 2026. `competitors.md` used Semantic Scholar's citer list for MedReasoner (12 papers). Google Scholar lists 13 citers. Together the two lists hold 17 distinct papers.

- **Already covered** by `competitors.md`:
  - In both lists: MedVol-R1, MediRound, PACE-MoE, Hepato-LLaVA, MedPixel, MedVeriSeg, MIRA, EliSeg.
  - Only on Semantic Scholar: CORE-Seg, MedSAM-Agent, Citrus-V.
- **Checked here:** the five papers below. They appear only on Google Scholar, except the LLM-reasoning survey, which is the "*Information Fusion* survey" in Semantic Scholar's list.

Full per-paper findings with quotes are in `competitors_scholar_addendum.json`.

| Paper | Venue | Full text read? | Mask guarantee or abstention? | Uses or re-evaluates U-MRG-14K? | Threat | Use in our paper |
|---|---|---|---|---|---|---|
| PathChat-SegR1: Reasoning Segmentation in Pathology via SO-GRPO ([ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/23c25501f5e1a74f2a94d5f796f65019-Abstract-Conference.html)) | ICLR 2026 | Yes (paper + supplement) | None. Its only "guarantee" is training convergence. Its learned `<SEG>`-timing policy decides *when* to segment, not *whether* to answer. | No | None | Light related-work citation. It is another `<SEG>` reasoning segmenter evaluated only by mean Dice. Its GAE value V(s_t) could be noted as an in-model quality estimate. No weights, so it is not a baseline. |
| Text-Guided Medical Image Segmentation: A Survey ([SSRN 7249378](https://doi.org/10.2139/ssrn.7249378)) | SSRN preprint 2026 | **No.** SSRN blocks automated access; only abstract and metadata were read. | Survey; none in the abstract | Unknown | Low | Cite as a 2026 survey that treats reasoning segmentation as its own category. **Read the PDF manually before submission.** |
| Towards Autonomous Decision-Making: A Survey of Multimodal Medical Reasoning ([SSRN 6732520](https://doi.org/10.2139/ssrn.6732520); [companion repo](https://github.com/ZJUMAI/Multimodal-Medical-Reasoning)) | SSRN preprint 2026 | **No.** Abstract and all 14 versions of the companion README were read. | None | Lists U-MRG-14K as a benchmark; reports no numbers | None | Optional citation: surveys treat U-MRG-14K as a reference benchmark, which is why auditing it matters. Not the *Information Fusion* survey. |
| A Survey of LLM Reasoning in Healthcare and Medicine ([TechRxiv](https://doi.org/10.36227/techrxiv.177127364.46765828/v1)) | TechRxiv; *Information Fusion* 2027 | **No.** TechRxiv and mirrors block automated access. | None (survey). It cites text- and diagnosis-level reliability work such as ConfAgents, none of it about masks. | At most lists it | None | Optional motivation citation. |
| Benchmarking LLMs on Authentic Cases from Medical Journals (ClinBench) ([ACL Anthology](https://aclanthology.org/2026.findings-acl.767/)) | Findings of ACL 2026 | Yes | None. Text/MCQ benchmark with no masks. | No | None | Not needed. |

**Verdict.** None of the five threatens the novelty claim, so the conclusion of `competitors.md` stands. Three surveys could not be read in full because their hosts block automated access, and no attempt was made to get around those blocks. Download the three PDFs manually before submission and check them for U-MRG-14K numbers or reliability claims.
