# Pending: plan clarifications from closing the adapter gaps (§6.1, §8.1)

Written 2026-11-04, before any GPU run. No model output exists. Nothing here changes the plan: the adapters follow `docs/analysis_plan.md` v1.0 as written. Where the plan is silent, ambiguous or (in A) arguably at odds with the released pipeline, the choice made is stated below. Each item needs your approval before it is appended to §16 (or rejected).

What changed (`docs/STATUS.md` section 4, item 1):
- MedReasoner writes per-token coordinate data for PACE (`x_coord_tokens_path`) for every chain, and sample 0's MedSAM2 low-res logits for SDC (`x_mask_logits_path`), §6.1 option (a). Code: `inference/medreasoner/sidecars.py`, `parse.py`, `medsam2.py`, `run.py`. Formats: `schema/predictions.md`, "Side files".
- MedPLIB, LISA and Citrus-V accept the explicit-category template of §4.7 (`--prompt-template explicit-category`; shared code in `inference/lisa/segtoken.py`).
- The sha256 of every adapter's `build_prompt()` output over the 2,480 items is in the manifest (`inference/prompt_hashes.py`; §8.1 item 1). Each hash was also reproduced from the template text quoted in §4 alone (`tests/test_adapters_prompts.py`).

## A. MedReasoner's question: stripped (plan §4) or verbatim (upstream)? **APPROVED 2026-11-17 (verbatim) — plan §16 Amendment 1**

§4 says, for all models: "`{question}` is `items.jsonl` `query` (= parquet `prompt[0]["content"]`), verbatim except for stripping leading/trailing whitespace". §4.1 inserts "the question" as `{Question}`. Upstream `eval/eval.py` (920fc2c) inserts `item['prompt'][0]['content']` without stripping. Before this change, the MedReasoner adapter followed upstream. The seg-token adapters already stripped.

The two differ on **7 of the 2,480 items**, each by one trailing space before the blank line that follows the question:

| row_idx | item_id |
|---|---|
| 349 | `patient0405_4CH_half_sequence_14_ultrasound_heart_left_heart_atrium_000.png` |
| 390 | `P54_R_DM_MLO_mammography_breast_lesion_001.png` |
| 447 | `coronacases_003_87_CT_lung_COVID-19_infection_002.png` |
| 538 | `CHNCXR_0650_1_X-Ray_chest_left_lung_000.png` |
| 645 | `image_940_fundus_retinal_optic_cup_000.png` |
| 829 | `P8W4Z0_sa_0_4_MRI_heart_right_heart_ventricle_000.png` |
| 1154 | `Part_1_1828_pathology_colon_epithelial_cells_001.png` |

**What the code does now:** it follows the plan and strips (`inference/medreasoner/prompt.py` `question_text`). The manifest hash for MedReasoner-Soft/Hard (`860e11be…a117f7`) is for the stripped prompts.

**Proposed amendment:** keep the upstream text verbatim for MedReasoner only. Reason: the reproduction gate (§8.2) compares against the paper's numbers, which came from the unstripped prompts, and MedReasoner's own RL training prompts were unstripped too. The effect on any metric is expected to be negligible, since it is one space on 0.3% of items. The manifest lines for MedReasoner-Soft/Hard would become `87274d93a24621aada9d2f4127b809121315d07c7b3671b1f0ddeb20858523c7`, computed the same way. Both values are recorded here so either decision can be checked (both recomputed 2026-11-04 from `benchmark/items.jsonl`).

**If you approve A, where the change goes** (corrected 2026-11-04; an earlier version of this note said "one line in `run.py`", which was wrong):
- The change goes in `inference/medreasoner/prompt.py` `question_text`, which would return `prompt_medreasoner` unstripped. It is the one function that both the run and the manifest hash call: `run.py` `Pipeline.batch_fn` (`self.reasoner.build_prompt(P.question_text(item), rgb)`), and `inference/prompt_hashes.py` `prompt_builder` and `filled_template`.
- Changing `run.py` alone would break that link. The run would send verbatim prompts while `python -I -m inference.prompt_hashes` still printed the stripped hash `860e11be…`. `--check-manifest` against amended `87274d93…` lines would then fail. Worse, with the manifest left unchanged it would pass while describing prompts that are never sent.
- `prompt.py` is in the manifest, so its hash line is updated in the same change. The two MedReasoner `build_prompt()` lines become `87274d93…`.
- The tests that encode the stripped form change with it:
  - `tests/test_adapters_modern.py::test_question_is_stripped_as_plan_section_4_says`;
  - the MedReasoner branch of `_expected` in `tests/test_adapters_prompts.py`;
  - `tests/test_adapters_prompts.py::test_real_items_have_what_the_templates_need`.
- Two tests now capture the prompts the run actually hands to the engine (`StubReasoner.generate`) and compare them with `prompt_hashes`. On the 2,480 real items they are also compared with the manifest line. A change to only one of the two paths therefore fails the suite:
  - `tests/test_adapters_modern.py::test_medreasoner_run_prompts_hash_like_prompt_hashes` (a full dry run, both checkpoints);
  - `tests/test_adapters_prompts.py::test_medreasoner_run_prompts_reproduce_the_manifest_hash`.

## B. Definition of the `build_prompt()` hash (§8.1 item 1): wording to confirm

§8.1 asks for "the sha256 of each adapter's `build_prompt()` output over all 2,480 items (one hash per model and template)". The plan does not define the combination or the text that is hashed. Used:
- **Combination:** sha256 of the UTF-8 bytes of the 2,480 prompts, in `items.jsonl` row order (`row_idx` 0..2479), concatenated with no separator.
- **Text hashed:** the string each adapter hands to the model's own tokenizer or template code.
  - MedReasoner: the chat-rendered prompt from the checkpoint's template (system turn, `<|vision_start|><|image_pad|><|vision_end|>`, the think=True text, generation prompt) as the dry run renders it. Real runs render with `processor.apply_chat_template`, and the adapter logs a warning if that ever differs. Proposal for the GPU run: treat that warning as a stop, because the manifest hash would then not describe the prompts sent.
  - MedPLIB and LISA: the full conversation string.
  - Citrus-V: the user message, which ms-swift's `citrus_v_infer` template then wraps.
- **Pairs:** 8 lines. They are MedReasoner-Soft and -Hard think=True (identical hashes); MedPLIB mecovqa, reasonseg and explicit-category; LISA reasonseg and mecovqa; and Citrus-V mecovqa (conditional, §3.2).
- **Not hashed:** the MedSAM2 and BiomedParse oracles take no instruction template. BiomedParse's prompt text is fixed by the hashed `category_map.csv`.

## C. SDC inputs (§6.1 option (a), §11.1): what the saved logits are

- **What is saved:** the third output of `SAM2ImagePredictor.predict`, `low_res_masks`, at the kept (highest predicted IoU) index of the points+box call, for sample 0. It is float32 of shape (256, 256) at MedReasoner's 1,024-pixel config.
- **The clamp:** the predictor clamps this array to [−32, 32] *after* computing the hard masks. The masks themselves come from bilinear upsampling (`align_corners=False`) of the unclamped logits, thresholded at 0. So if p_i is built from the saved array, ŷ_i = 1{p_i > 0.5} can differ from the cached mask, but only at boundary pixels next to a low-res logit beyond ±32. Elsewhere sigmoid(±32) is 1 or 0 to machine precision, so S_sdc is unaffected.
- **Proposal:**
  - define ŷ from the saved logits, exactly as §11.1 reads (no change);
  - report the per-item agreement Dice(upsample(saved) > 0, cached mask), via `inference.medreasoner.sidecars.logits_mask_dice`, as a data-quality check analogous to option (b)'s acceptance rule: ≥ 0.999 on ≥ 99% of items.
- **An exact alternative inside the predictor's public API (not implemented; for your decision).** An earlier version of this note said the unclamped logits could only be saved with a forward hook that departs from the upstream predictor API. That was wrong (corrected 2026-11-04):
  - **The argument.** `SAM2ImagePredictor.predict` has a public `return_logits` argument (`sam_zoo/sam2/sam2_image_predictor.py` @ 920fc2c L244, passed on to `_predict` at L291-L298).
  - **What it returns.** With `return_logits=True`, the first output is not the 0/1 masks. It is the 840×840 logits that `postprocess_masks` computed from the *unclamped* low-res logits (L431-L432). At the predictor's defaults (`max_hole_area = max_sprinkle_area = 0`, L25-L26), `postprocess_masks` is only `F.interpolate(..., "bilinear", align_corners=False)` (`utils/transforms.py` L76-L118).
  - **Masks stay bit-identical.** The clamp (L434) applies only to the third output. The hard mask is that same tensor `> mask_threshold` (0.0, L435-L436), so the adapter could threshold it itself and get bit-identical masks.
  - **SDC becomes exact.** The kept candidate's full-resolution logits are exactly the pre-sigmoid p_i of §11.1 ("upsampled to 840 × 840 by its own post-processing"), with no ±32 boundary discrepancy.
  - **Option (a) can stay too.** The clamped low-res array is still returned, so option (a) can be kept alongside.
  - **Cost: storage.** 840×840 float32 is 2.8 MB per sample-0 item, about 7.0 GB per checkpoint over 2,480 items. The low-res file is 0.26 MB, about 650 MB per checkpoint.
  - **Cost: plan text.** §6.1 (a) names the *low-resolution* logits, so saving the full-resolution ones, instead or as well, needs an amendment.
  - **Choices.**
    1. Keep (a) as implemented: plan as written, with the agreement check above.
    2. Save the full-resolution logits of sample 0 via `return_logits=True` (exact SDC, about 7 GB per checkpoint).
    3. Keep (a) and use the identity that a clamped entry is exactly ±32.0 in the saved file. On every item whose kept low-res logits have no entry at ±32.0, the saved array equals the unclamped one and p_i is exact, up to the float rounding of the numpy re-upsampling. The analysis can report how many items that covers.

## D. PACE (§11.1): edge cases the plan does not cover (none can occur with Qwen2.5)

The tokenizer of both checkpoints (`tokenizer.json`, identical, sha256 `9c5ae00e…fdafa`) splits every `\p{N}` character into its own pre-token, and no vocabulary entry contains an ASCII digit together with any other character. Every coordinate digit is therefore exactly one token. The file format still records the general case, so the analysis can apply §11.1 literally:
- **Several digits in one token:** each digit's `place` is listed, and the plan's rule (count the entropy once, at the most significant digit) is applied by the analysis.
- **A token carrying digits of two different coordinates:** §11.1 is silent. Proposal: count the token once for each coordinate it carries digits of, at that coordinate's most significant digit.
- **Exponent notation (`1e2`):** exponent digits get `place = null`. Proposal: ignore them in PACE. A decimal point is handled as §11.1 says (places −1, −2, …).
- **`coords_match_parsed = false`:** the answer parsed, but the 8 numbers cannot be located in the text unambiguously. It cannot happen for a well-formed answer object and needs, for example, a repeated key nested inside another object. Proposal: S_pace is undefined there, and the item is reported as a signal failure (as for any missing signal). These chains still have masks, so this is not a forced abstention. The count is reported.
- **Entropies of sampled tokens outside the top-20:** they use the generated token's log-prob as one more observed value, so the "lower" bound stays valid. This is the same convention as `coord_token_entropy`, so the file's mean entropy equals that signal.

## E. Explicit-category prompt (§4.7): scope

§4.7 runs the explicit-category prompt for MedPLIB only. The template code is shared, so LISA and Citrus-V accept `--prompt-template explicit-category` too. Only the MedPLIB pair is hashed in the manifest, and running the others would need an amendment. An item with an empty `category` becomes an error record and never gets a silently wrong prompt. None of the 2,480 items has an empty category; there are 96 distinct categories.
