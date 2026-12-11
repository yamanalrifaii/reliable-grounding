# Cached prediction format

Every model adapter in `inference/` writes this format; `rgcal` and `benchmark/score.py` read it. Calibration and scoring are offline, so each model runs once, on its own environment, and nothing else needs a GPU.

## Layout

```
runs/<model>/<run_id>/
  meta.json              # run-level metadata (see below)
  predictions.jsonl      # one record per (item_id, sample_idx)
  masks/<item_id_safe>__<sample_idx>.png
  <subdir>/<item_id_safe>__<sample_idx>.<ext>   # optional side files, referenced from signals (see "Side files")
```

- `<item_id_safe>`: `item_id` with every character outside `[A-Za-z0-9._-]` replaced by `_`. Two ids that collide after this must be disambiguated by appending `__<sha1(item_id)[:8]>`.
- Masks: single-channel 8-bit PNG, 840×840 (U-MRG image size), values 0 or 255. Adapters resize model output back to 840×840 with nearest-neighbour before writing.

## `predictions.jsonl` record

| Field | Type | Meaning |
|---|---|---|
| `item_id` | str | Exactly as in `benchmark/items.jsonl`. |
| `model` | str | e.g. `medreasoner-soft-7b`, `medplib-7b-2e`, `lisa-7b-v1`, `citrus-v-8b`, `medsam2-oracle-box`, `biomedparse-oracle-text`. |
| `run_id` | str | Matches the directory name. |
| `sample_idx` | int | 0 = greedy/deterministic output; 1..K = sampled chains. |
| `mask_path` | str or null | Relative to the run directory. null if the model produced no mask. |
| `mask_empty` | bool | True if the mask has no foreground pixels or no mask was produced. |
| `pred_box` | [x1,y1,x2,y2] or null | Absolute pixels on the 840×840 image, if the model emits a box. |
| `pred_points` | [[x,y],...] or null | Same frame. |
| `seg_emitted` | bool or null | `<SEG>`/`[SEG]`-style models: whether the token was actually generated. null for other models. |
| `text` | str | Raw model output (may be empty). |
| `signals` | object | Uncertainty signals, all optional, null if unavailable (see below). |
| `latency_s` | float | Wall-clock seconds for this record. |
| `error` | str or null | Exception text if inference failed for this item. |

## `signals` keys (use these names; add new ones with a `x_` prefix)

| Key | Meaning |
|---|---|
| `seq_logprob` | Sum of token log-probs of the generated answer. |
| `mean_token_entropy` | Mean entropy over generated tokens (from top-k log-probs; record k in `meta.json`). |
| `coord_token_entropy` | Mean entropy over the digit tokens of box/point coordinates only. |
| `seg_token_prob` | Probability assigned to the `<SEG>`/`[SEG]` token at the step it was (or could have been) emitted. |
| `seg_pred_iou` | Segmenter's own predicted IoU for the kept mask (SAM-family IoU head). |
| `seg_multimask_ious` | List of predicted IoUs for all multimask outputs. |
| `seg_prompt_agreement` | Dice between masks from box-only, points-only and box+points prompts (mean pairwise), for box/point models. |
| `router_entropy` | MedPLIB: mean entropy of MoE router distributions over answer tokens. |
| `router_logits_path` | MedPLIB: relative path to an `.npy` of per-layer router logits, if saved. |
| `presence_pvalue` | BiomedParse: built-in object-presence p-value. |
| `box_out_of_image` | Predicted box extends beyond the 840×840 frame. |

Every signal named `router_logits_path` or `x_<name>_path` holds a path relative to the run directory (no leading `/`, no `..`) or null, and the file must exist (`inference.common.validate_run` checks this).

Multi-sample signals (mask agreement across the K chains) are computed offline by `rgcal` from the masks of samples 1..K, not by adapters.

## Side files

| Directory (signal) | Written by | Content |
|---|---|---|
| `coord_tokens/<item_id_safe>__<sample_idx>.json` (`x_coord_tokens_path`) | MedReasoner, every chain that returned log-probs | Per-token coordinate data for PACE (plan §6.1, §11.1); format below |
| `mask_logits/<item_id_safe>__0.npy` (`x_mask_logits_path`) | MedReasoner, sample 0 only, when MedSAM2 ran | MedSAM2 low-resolution logits of the kept joint-prompt mask, for S_sdc (plan §6.1, §11.1); format below |
| `masks_box/`, `masks_points/` (`x_mask_box_path`, `x_mask_points_path`) | MedReasoner | 840×840 0/255 PNGs of the box-only and points-only MedSAM2 masks |
| `masks_alt_t<thr>/` (`x_alt_mask_path`) | MedPLIB, LISA, Citrus-V | The same mask binarised at the alternative threshold |
| `router/` (`router_logits_path`) | MedPLIB | MoE router logits, float16 `.npy` |

`<item_id_safe>` is the same name as in `masks/`. Records whose side file does not apply carry the key with value null (MedReasoner: `x_mask_logits_path` is null for samples 1..K and for parse failures; `x_coord_tokens_path` is null only when the engine returned no log-probs). Error records (`error` not null) have no side files.

### MedReasoner extras that the analysis needs (plan §6.1)

| Key | Meaning |
|---|---|
| `x_n_tokens` | Number of generated tokens, the final EOS included (vLLM keeps it in `token_ids` and `logprobs`). S_conf = exp(`seq_logprob` / `x_n_tokens`). |
| `x_n_coord_tokens` | Number of coordinate-digit tokens (= entries of the coordinate-token file). |
| `x_coord_tokens_path` | Coordinate-token file of this chain (below). |
| `x_mask_logits_path` | Low-resolution logit map of sample 0's kept joint mask (below). |
| `x_pred_box_raw`, `x_seg_pred_iou_{box,points}`, `x_seg_object_score_logit[_{box,points}]`, `x_mask_box_path`, `x_mask_points_path` | See `inference/medreasoner/README.md`. |

**Coordinate-token file** (`rg-coord-tokens/1`; `inference/medreasoner/sidecars.py`). One JSON object per chain:

| Field | Meaning |
|---|---|
| `format` | `"rg-coord-tokens/1"` |
| `item_id`, `sample_idx` | The record it belongs to. |
| `logprob_top_k`, `entropy_estimator` | k of the top-k log-probs (20) and the entropy estimator (`"lower"`), as in `meta.json`. |
| `n_tokens` | = `x_n_tokens`. |
| `answer_found` | The text has an `<answer>{...}</answer>` block (searched in the decoded tokens). |
| `parse_ok` | = `x_parse_ok`. |
| `coords_match_parsed` | The 8 numbers mapped to coordinates equal the parsed raw box and points (null when parsing failed; when false, no digit is mapped). |
| `coords` | Mapped numbers, in coordinate order: `{"coord": 0..7, "name", "text", "value"}`; names `bbox_x1, bbox_y1, bbox_x2, bbox_y2, points_1_x, points_1_y, points_2_x, points_2_y`. `value` is null when `text` is not a finite float (e.g. `1e999` or an integer of 309+ digits); such an answer always fails to parse (`parse_ok` false). |
| `tokens` | One entry per generated token that carries a digit inside `[...]` of the first `<answer>{...}</answer>` JSON object (the tokens `coord_token_entropy` averages), **in output order**. |

Each `tokens` entry: `pos` (index among the generated tokens), `token_id`, `token` (the tokenizer's decode of that one id), `logprob` (of the generated token), `rank` (its vocabulary rank under the raw model distribution, 1 = most likely; null if the engine gave none), `top_token_ids` and `top_logprobs` (the engine's top-k, most likely first; the generated token is among them unless `rank` > k), `entropy` (nats, the `entropy_estimator` applied to the top-k plus the generated token when it is outside them; the mean over the file's tokens equals `coord_token_entropy`), and `digits`: one `{"coord", "place"}` per digit character the token carries, in text order, where the digit stands for 10^`place` of coordinate `coord` (integer digits `L-1 … 0`, fraction digits `-1, -2, …`; `place` null for exponent digits; `coord` null when the number is not one of the 8 coordinates). With the Qwen2.5 tokenizer of both MedReasoner checkpoints, every ASCII digit is a token of its own, so each entry has exactly one digit. PACE_coord (plan §11.1) = Σ over the tokens with a digit of that coordinate of 10^(largest such `place` in the token) × `entropy`; S_pace = −(1/8) Σ_coord PACE_coord.

**Mask-logit file**: `numpy.save` of a float32 array of shape `(image_size/4, image_size/4)`, i.e. **(256, 256)** for MedReasoner's 1,024-pixel MedSAM2 config (`meta.json["x_mask_logits"]["shape"]`). It is `low_res_masks[best]` returned by `SAM2ImagePredictor.predict` for the points+box call, where `best` is the kept (highest predicted IoU) candidate. The predictor clamps it to [−32, 32]. Upsampling it to 840×840 with bilinear interpolation, `align_corners=False` (SAM2's `postprocess_masks`; numpy twin `inference.common.masks.upsample_logits`) gives per-pixel logits whose sign is the stored mask (exact except, at most, at boundary pixels next to a low-res logit beyond ±32; `inference.medreasoner.sidecars.logits_mask_dice` measures it). p = sigmoid of those logits is the input of S_sdc.

## `meta.json`

`model`, `run_id`, `weights` (HF id or URL + revision/commit), `code_commit`, `env` (python, torch, transformers, vllm versions), `decoding` (temperature, top_p, top_k, max_new_tokens, K), `logprob_top_k`, `gpu`, `started_at`, `finished_at`, `n_items`, `image_variant` (`released-grey` or `colour-restored`), `notes`.
