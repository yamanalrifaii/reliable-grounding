# MedReasoner-Soft-7B / -Hard-7B adapter

Runs the released MedReasoner reasoners frozen on the corrected U-MRG-14K test set and writes the cached-prediction format (`schema/predictions.md`). Each record is one chain: sample 0 is greedy and samples 1..K are seeded samples. Each chain is parsed like upstream and segmented by frozen MedSAM2 the way upstream's `statistic.py` does it.

| | |
|---|---|
| Reasoners | `zzzyzh/MedReasoner-Soft-7B` @ `14c68998667e0336643bfbca8a15f9bbbdb81423`, `zzzyzh/MedReasoner-Hard-7B` @ `1e53d235a0213d1e0ce668ae95f52e4521fdda4f` (Qwen2.5-VL-7B architecture, 8.29B params, bf16) |
| Segmenter | `wanglab/MedSAM2` @ `e4a6f35edd7e091619cbc0750f462f1574e23955` `MedSAM2_latest.pt` (sha256 `c92743b9…1060`), built with MedReasoner's vendored `sam_zoo/sam2` |
| Upstream code mirrored | `PRIS-CV/MedReasoner` @ `920fc2cf09f3620fcd33bdc62ba5db7d538b5662` |
| Model names in `runs/` | `medreasoner-soft-7b`, `medreasoner-hard-7b` |
| Stack | Python 3.10, torch 2.6.0, transformers 4.52.4, vLLM 0.8.5.post1 (`requirements.txt`) |

## What is mirrored from upstream (file and line at `920fc2c`)

| Step | Upstream | Here |
|---|---|---|
| User prompt | `eval/eval.py` L42-L77 template, `Question` = parquet `prompt[0].content`, `Answer` example L100 | `prompt.py` (byte-identical, SHA-256 `829e9e81…cb39`, checked by the tests); `Question` = `items.prompt_medreasoner` (that `content`) verbatim, not stripped, as upstream (`prompt.question_text`; plan §16 Amendment 1, which limits §4's whitespace stripping to the other models). 7 of the 2,480 questions end in one trailing space, which is kept. |
| Message layout | `eval/eval.py` L94-L104: image part, then the full template text, including its literal `"<image>\n"` | `--prompt-variant eval` (default) |
| Training layout | `verl/utils/dataset/rl_dataset.py` L462-L527: same template, with `<image>` *replaced* by the image placeholder | `--prompt-variant train` (the two prompts differ by the 7-character text `<image>`) |
| Chat template | checkpoint `chat_template.jinja` (default system prompt added) via `processor.apply_chat_template` (`eval/eval.py` L107) | same call; `prompt.render_chat` must match it (a warning is logged if not) |
| Image | parquet PNG (RGB 840x840) through `qwen_vl_utils` (`convert("RGB")`, `smart_resize`) | PNG cache, `convert("RGB")`; the adapter checks that `smart_resize(840, 840)` = 840x840 under the checkpoint's `min_pixels`/`max_pixels`, so coordinates stay in the 840 frame (upstream never rescales) |
| Greedy decoding | `eval/eval.py` L111: HF `generate(max_new_tokens=2048, do_sample=False)`; `generation_config.json` adds `repetition_penalty=1.05`, EOS `[151645, 151643]` | sample 0: vLLM `temperature=0`, `repetition_penalty=1.05`, `max_tokens=2048`; EOS ids from the generation config |
| Parsing | `eval/utils.py` L7-L29 (first `<answer>{…}</answer>`, `'`→`"`, `raw_decode`, `bbox`/`points_1`/`points_2`); any failure there or in IoU/pDice is an error (`eval/eval.py` L147-L155) | `parse.py`: line-for-line port plus the implicit validity checks; failures are recorded with no mask (`x_parse_ok=false`, `x_parse_error`) |
| MedSAM2 build | `eval/statistic.py` L22, L44-L54: `sam_zoo` on `sys.path`, Hydra re-initialised on `sam_zoo/sam2`, `SAM2ImagePredictor(build_sam2("sam2_hiera_t512.yaml", ckpt))` | `medsam2.MedSam2Predictor` |
| MedSAM2 prompts | `eval/statistic.py` L196 `set_image(np.array(image))`; L202-L227: points only, box only, both; `multimask_output=True` (default); keep `masks[np.argsort(scores)[::-1][0]]` | `medsam2.segment_three_ways`, same order and arguments. The record mask is points+box (the paper's main setting); box-only and points-only masks go to `masks_box/` and `masks_points/` |

### Differences from upstream (deliberate, all recorded in `meta.json`)

- **Engine.** Greedy decoding runs on vLLM, not HF `generate` (upstream ran the MedReasoner checkpoints through `eval/eval.py` with HF; `scripts/eval_grounding.sh` L29-L55). The two are not bit-identical: kernels and batching differ. Upstream's own vLLM path (`eval/vllm_eval.py`, used for the baseline VLMs) is also effectively greedy under the released generation config.
- **K sampled chains.** Each request gets an explicit `SamplingParams` with `top_k=-1`, plus `--temperature` and `--top-p` (default 1.0 / 1.0, which is verl's rollout setting), `repetition_penalty=1.05`, `n=K` and `logprobs=20`. Offline `LLM.generate` with explicit params never applies the checkpoint's `top_k=1, top_p=0.001` (`vllm/entrypoints/llm.py` L272-L278 @ v0.8.5), so the K chains really differ.
  - **Seeds.** At the default `--sampling-seed 0` the per-item seed is plan §5's `int(sha256(item_id)[:8], 16)`; a non-zero `--sampling-seed` hashes `"{sampling_seed}|{item_id}"` the same way (non-confirmatory re-draws only). vLLM V1 gives child `i` of an `n=K` request the seed `seed+i` (`vllm/v1/engine/parallel_sampling.py` L46-L74), so a resumed chain is re-drawn with the same seed.
- **Parse tightening.** Booleans and non-finite numbers in the answer JSON are rejected. Python's `json` accepts `NaN`, but the schema stores finite numbers only.
- **Inverted boxes** (x1 > x2 or y1 > y2) go to MedSAM2 unchanged, as upstream does. `pred_box` stores the sorted box, because rgcal's validator rejects x1 > x2; the raw box is kept in `x_pred_box_raw` and the case is flagged in `x_box_inverted`.
- **MedSAM2 config.** The vendored `sam2_hiera_t512.yaml` resolves to `configs/sam2.1/sam2.1_hiera_t512.yaml` with `image_size: 1024`, while the official MedSAM2 config of the same name uses 512 (bowang-lab/MedSAM2 @ `332f30d`). The default here is upstream MedReasoner's 1024. `meta.json["x_segmenter_image_size"]` records the value used.

## Signals (per record)

| Key | Meaning |
|---|---|
| `seq_logprob`, `mean_token_entropy` | All generated tokens, including EOS. Entropy is in nats, from the top-20 using the `lower` estimator (`--entropy-estimator`). vLLM 0.8.5 V1 log-probs come from the **raw, untempered** model distribution |
| `coord_token_entropy` | Mean entropy of the digit tokens inside `[...]` of the **parsed** (first) answer; the `1`/`2` in `points_1`/`points_2` are excluded |
| `seg_pred_iou`, `seg_multimask_ious` | MedSAM2's predicted IoU for the kept points+box mask, and for all 3 multimask outputs |
| `seg_prompt_agreement` | Mean pairwise Dice of the points, box and points+box masks (two empty masks count as Dice 1) |
| `box_out_of_image` | Predicted box outside 840x840 (filled in by the writer) |
| `x_parse_ok`, `x_parse_error`, `x_finish_reason`, `x_n_tokens`, `x_n_coord_tokens` | Output bookkeeping |
| `x_mean_logprob`, `x_answer_mean_logprob`, `x_coord_mean_logprob` | Length-normalised log-likelihoods. This is the "model confidence" option (a) in `baselines_compute.md` |
| `x_answer_token_entropy`, `x_think_token_entropy` | Entropy over the `<answer>` block and over the `<think>` body |
| `x_seg_pred_iou_{box,points}`, `x_seg_multimask_ious_{box,points}`, `x_seg_object_score_logit[_{box,points}]`, `x_dice_{points_box,points_joint,box_joint}` | Per-prompt-mode segmenter outputs. The object-score logit is read by a forward hook, because `predict` does not return it |
| `x_mask_box_path`, `x_mask_points_path` | 840x840 0/255 PNGs of the box-only and points-only masks (statistic.py's `dice_bbox` and `dice_points` columns) |
| `x_coord_tokens_path` | Per-token coordinate data for PACE (plan §6.1, §11.1): `coord_tokens/<item_id_safe>__<sample_idx>.json`, every chain that returned log-probs (format `rg-coord-tokens/1` below) |
| `x_mask_logits_path` | Sample 0 only: MedSAM2's low-res logits of the kept points+box mask, for S_sdc. `mask_logits/<item_id_safe>__0.npy`, float32 (256, 256), clamped to [-32, 32]; null for samples 1..K and parse failures |

The multi-sample signal (mask agreement across chains 1..K) is computed offline by `rgcal`.

### Side files for PACE and SDC (`sidecars.py`)

**`coord_tokens/*.json`** (one per chain). For each generated token that carries a digit inside `[...]` of the first `<answer>{...}</answer>` JSON object (the tokens behind `coord_token_entropy`), in output order: `pos`, `token_id`, `token` (tokenizer decode of the id), `logprob`, `rank`, `top_token_ids` / `top_logprobs` (vLLM's top-20, most likely first), `entropy` (`lower` top-20 estimate, nats) and `digits` = `[{"coord": 0-7, "place": p}]` (the digit is worth 10^p of coordinate `coord`: bbox x1, y1, x2, y2, points_1 x, y, points_2 x, y). The file also holds `n_tokens` (= `x_n_tokens`), `parse_ok`, `coords_match_parsed` and the 8 parsed numbers (`coords`; a `value` that is not a finite float, such as `1e999`, is null, and such an answer never parses). The full field list is in `schema/predictions.md` ("Side files").

- **vLLM API (v0.8.5).** `CompletionOutput.logprobs` is a list with one `dict[token_id, Logprob(logprob, rank, decoded_token)]` per generated token. V1 puts the sampled token first, then the top-k by rank (`v1/engine/logprobs.py` `_make_logprob_dict`), so a step has 20 entries, or 21 when the sampled token is outside the top-20. The values are the raw model log-softmax, before temperature and penalties (`v1/sample/sampler.py` L28-L36). `token_ids` and `logprobs` include the final EOS (`v1/engine/detokenizer.py` L111). `decoded_token` is the byte-level BPE piece, so the file stores the adapter's per-id decode instead.
- **Tokenizer.** In both checkpoints' `tokenizer.json` (identical, sha256 `9c5ae00e…fdafa`), the pre-tokenizer splits `\p{N}` one character at a time, and no vocabulary entry contains an ASCII digit together with anything else (`0`-`9` are ids 15-24). So every coordinate digit is exactly one token, and PACE's "one token carries several digits" case cannot occur. The code handles it anyway.
- **PACE from the file:** PACE_coord = Σ over that coordinate's tokens of 10^place × entropy; S_pace = -(1/8) Σ PACE_coord.

**`mask_logits/*.npy`** (sample 0). `SAM2ImagePredictor.predict` returns `(masks, iou_predictions, low_res_masks)`. `low_res_masks` is (3, 256, 256) float32 at MedReasoner's 1,024-pixel config, clamped to [-32, 32] (`sam2_image_predictor.py` L431-L434). The file is the kept candidate's map. The 840×840 mask is the bilinear upsampling (`align_corners=False`) of the *unclamped* logits, thresholded at 0, so re-upsampling the saved map (`inference.common.masks.upsample_logits`) reproduces the mask except, at most, at boundary pixels next to a logit beyond ±32. `sidecars.logits_mask_dice` measures this per item. An exact alternative inside the public API is awaiting your decision (`docs/amendments_pending/inference.md` C): `predict(..., return_logits=True)` returns the unclamped 840×840 logits, whose sign is the mask bit for bit. Each run checks its side files at the end (`sidecars.validate_sidecars`). A chain that fails after writing side files becomes an error record, and its side files are deleted.

## Setup (GPU machine, linux-64)

```bash
cd /path/to/reliable-grounding
conda create -n rg-medreasoner python=3.10 -y && conda activate rg-medreasoner
pip install -r inference/medreasoner/requirements.txt
pip install --no-deps -e .                       # or: export PYTHONPATH=$PWD

# Upstream code. Only sam_zoo/ is imported, from the checkout; nothing is installed from it.
git clone https://github.com/PRIS-CV/MedReasoner.git third_party/MedReasoner
git -C third_party/MedReasoner checkout 920fc2cf09f3620fcd33bdc62ba5db7d538b5662
test -L third_party/MedReasoner/sam_zoo/sam2/sam2_hiera_t512.yaml   # git symlink -> configs/sam2.1/sam2.1_hiera_t512.yaml

# Weights at pinned revisions (about 34 GB in total).
huggingface-cli download zzzyzh/MedReasoner-Soft-7B --revision 14c68998667e0336643bfbca8a15f9bbbdb81423
huggingface-cli download zzzyzh/MedReasoner-Hard-7B --revision 1e53d235a0213d1e0ce668ae95f52e4521fdda4f
huggingface-cli download wanglab/MedSAM2 MedSAM2_latest.pt --revision e4a6f35edd7e091619cbc0750f462f1574e23955 --local-dir weights/MedSAM2
export RG_SAM2_ROOT=$PWD/third_party/MedReasoner/sam_zoo
export RG_MEDSAM2_CKPT=$PWD/weights/MedSAM2/MedSAM2_latest.pt
```

**Images.** Fill the PNG cache where the parquet lives, then copy it over. This keeps the GPU box free of the parquet and of pyarrow:

```bash
# on the Mac
.venv/bin/python -m inference.common.images --cache-dir cache/images_released-grey
rsync -a cache/images_released-grey/ gpu:reliable-grounding/cache/images_released-grey/
rsync -a benchmark/items.jsonl gpu:reliable-grounding/benchmark/
```

## Run

```bash
COMMON="--image-cache cache/images_released-grey --no-extract"

# 0. Smoke test without a model (also works on the Mac)
python -m inference.medreasoner.run --dry-run --limit 5 --k-samples 2 --runs-dir /tmp/rg-runs $COMMON

# 1. 50-item pilot: measures chain length and throughput before the full run
python -m inference.medreasoner.run --variant soft --run-id pilot50-k8 --sample 50 --seed 0 --k-samples 8 $COMMON

# 2. Full test set, greedy + K=8, both checkpoints. Re-running the same command resumes.
# Run IDs are unique across models (rgcal matches score rows on run_id; docs/STATUS.md).
python -m inference.medreasoner.run --variant soft --run-id soft-full-k8 --k-samples 8 --batch-size 64 $COMMON
python -m inference.medreasoner.run --variant hard --run-id hard-full-k8 --k-samples 8 --batch-size 64 $COMMON

# 3. Check the runs (rgcal also checks samples 0..K per item; each run already checked its side files)
python -m inference.common.validate runs/medreasoner-soft-7b/soft-full-k8 runs/medreasoner-hard-7b/hard-full-k8
```

**Options.**
- `--subset clean_shared_strict` (or any flag expression), `--group6 CT`, and `--shard i/N` to split the work across GPUs. Shards can share one run directory on a local disk.
- `--prompt-variant train` reproduces the RL training prompt.
- `--temperature`, `--top-p` and `--sampling-seed` control the K chains. Changing any of them requires a new `--run-id`: reopening a run with different decoding settings raises `MetaMismatchError`.

## Expected GPU memory and runtime

These are estimates from `research_notes/Reliable grounding paper checks/baselines_compute.md`, derived from parameter counts and typical vLLM throughput. **None was measured.** Use the pilot to measure them.

**Memory.**
- The bf16 weights are 16.6 GB, and vLLM reserves `--gpu-memory-utilization` of the card (default 0.80).
- MedSAM2 runs in the same process and needs about 1–2 GB.
- 48 GB is comfortable with the defaults.
- A 24 GB card is the minimum. The default 0.80 leaves vLLM almost no KV cache there, so use `--gpu-memory-utilization 0.90 --max-model-len 4096` (the prompt is ~1.6K tokens plus up to 2,048 generated). That leaves ~2.4 GB for MedSAM2 and a ~2–3 GB KV budget.
- If vLLM reports no memory for cache blocks, lower `--batch-size` or raise the utilization.

**Runtime for 2,480 items, greedy + K=8.**

| Card | ~300 tokens per chain | ~1,000 tokens per chain |
|---|---|---|
| 48 GB (L40S / A6000) | ~1.35 h | ~4.1 h |
| 24 GB | ~2.8 h | ~8.7 h |
| A100-80GB | ~0.7 h | ~2.1 h |

- Greedy alone takes ~0.3 h on 48 GB.
- MedSAM2 adds ~0.3–0.5 h: one encoder pass per image, then 27 decoder calls per item for 9 chains × 3 prompt modes.

**Disk.** Masks run ~0.5–1 GB per checkpoint (3 PNGs per chain). The coordinate-token files add about 10–20 KB per chain (~0.3 GB for greedy + K=8), the sample-0 logit maps 256 KB per item (~0.65 GB).

## Not verified without a GPU

The dry run exercises everything except the three external calls:
- `vllm.LLM(...)` / `generate`
- `AutoProcessor.apply_chat_template`
- `build_sam2` / `SAM2ImagePredictor.predict`

On first use on the GPU, check:
1. **The chat template.** The log line about it must not warn.
2. **Greedy Dice.** Greedy Dice on the full set should land near the paper's 37.78 (MedSAM2, points+box). vLLM vs HF differences should move it by well under a point.
3. **The K chains differ.** Look at the pilot's texts.
4. **`x_seg_object_score_logit` is not null.** If it is null, the hook did not fire.
5. **Side files.** The run's JSON summary must list no `problems` (they include `sidecars.validate_sidecars`). In a few `coord_tokens/*.json`, each `token` is one digit and `top_logprobs` has 20 entries. `sidecars.logits_mask_dice` should be ≥ 0.999 on almost every item.
