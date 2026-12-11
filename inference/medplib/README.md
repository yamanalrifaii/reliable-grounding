# MedPLIB-7b-2e adapter

`python -m inference.medplib.run` writes `runs/medplib-7b-2e/<run_id>/` in the cached-prediction format (`schema/predictions.md`).

- **Weights:** HF [`Huangxs/MedPLIB-7b-2e`](https://huggingface.co/Huangxs/MedPLIB-7b-2e) at `4720f90b5b38e18cf869c4d62815e5388bbc4e8d`.
- **Code:** [ShawnHuang497/MedPLIB](https://github.com/ShawnHuang497/MedPLIB) at `5ab54bcd72140a5e4aade727d713a46760da49e7`. The adapter imports the model classes, `parse_args`, the dataset preprocessing and the conversation templates from a checkout of that commit. It never re-implements the model.
- **Status:** dry run tested on CPU. **The real path has never been executed** (no GPU here); see "Not verified" below.

## What it mirrors

Everything follows the authors' pixel-grounding evaluation (README "Pixel Grounding" command, `model/eval/vqa_infer.py --eval_seg --moe_enable --region_fea_adapter`). File and line references are to `5ab54bc`.

| Step | Upstream | Adapter |
|---|---|---|
| Distributed init | `deepspeed.init_distributed(dist_backend='nccl')`, `vqa_infer.py` L185 | same. Without the `deepspeed` launcher it sets `RANK=0 WORLD_SIZE=1 MASTER_ADDR/PORT` first. |
| Seed | `set_seed(42)` L186 | same, plus a per-chain seed (below) |
| Arguments | `parse_args` L34-119 | upstream `parse_args` with the README flags |
| Tokenizer | `use_fast=False, legacy=True`, `model_max_length=2048`; `<SEG>` id L191-199 | same |
| Model | `MedPLIBForCausalLM.from_pretrained(..., bf16, low_cpu_mem_usage, ignore_mismatched_sizes, **vars(args), test_only=True)` L225-231, then `resize_token_embeddings` L239-242 and `.to(bf16, cuda)` L248-249 | same. Also passes `mm_vision_tower=<CLIP>`, because the released `config.json` hard-codes the authors' path `/public/home/.../clip-vit-large-patch14-336`. |
| Prompt | MeCoVQA-G `"<image>\n<question>"` → `preprocess_multimodal` (`<im_start><image><im_end>`) → `conv_templates['v1']` → `preprocess_v1` → cut after the last `:` token (29901, `"ASSISTANT:"`) L523-525 | same functions. Each prompt is also checked against `build_prompt()`. |
| Images | `cv2.imread`→RGB; SAM-Med2D `ResizeLongestSide(256)`, normalise, centre-pad; CLIP `ResizeLongestSide(336)`, pad with the CLIP mean, `CLIPImageProcessor` (`LazySupervisedDataset.py` L535-556) | same methods, on a dataset instance created without `__init__` |
| Decoding | `MedPLIBForCausalLM.evaluate` (`model/MedPLIB.py` L574-680): greedy `generate`, last-layer hidden states, `text_hidden_fcs`, first `<SEG>`, SAM-Med2D decoder (`multimask_output=False`), `postprocess_masks` to 840×840 | an instrumented copy (`MedPLIBBackend.chain`) that calls the same model methods |
| Threshold | `sigmoid > 0.1` (`vqa_infer.py` L565) | same: the recorded mask (`mask_path`, the only mask `benchmark/score.py` and `rgcal` read) is `sigmoid > 0.1` by default. `sigmoid > 0.5` is also saved as `x_alt_mask_path` (`masks_alt_t0.5/`) as a sensitivity check. |

## Deliberate differences

All of these are recorded in `meta.json`.

1. **Honest `seg_emitted`.**
   - When no `<SEG>` is generated, upstream silently decodes the hidden state at position −2 (`MedPLIB.py` L642-644).
   - The adapter keeps that fallback mask, so Dice stays comparable with upstream, but writes `seg_emitted=false` and `x_seg_fallback=true`.
   - Score abstention on `seg_emitted`, not on `mask_empty`.
2. **Off-by-one in `evaluate` at `5ab54bc`.**
   - The July 2026 refactor builds the `<SEG>` position mask with `build_seg_token_mask(output_ids)` (L310-355, L622-625). That mask has prompt + n positions, while the concatenated generation hidden states have prompt + n − 1.
   - So `last_hidden_state[seg_token_mask]` should raise an `IndexError` on every item.
   - The adapter drops the last (always-false) column. This equals the original release's mask: commit `3fc2b92`, `MedPLIB.py` L567-581, which prepends 575 zeros to `output_ids[:, 1:] == seg`.
   - The original release had a second bug. It replaced the embedding whenever exactly one `<SEG>` was generated (`elif pred_embeddings.shape[0]:`, L599-600). For a bare `<SEG></s>` answer that bug happens to pick the same hidden state.
3. **Sampled chains 1..K.** Upstream hard-codes `do_sample=False` (L600). Chain 0 stays greedy; chains 1..K use `--temperature/--top-p/--top-k`.
4. **Token statistics** come from the raw logits `lm_head(final normed hidden state)` of every step. These are exactly the forward's logits (`medplib_moe_llama.py` L388-389), unaffected by temperature or top-p.
5. **Router logits.**
   - The hooks sit on the same modules as upstream's `--return_gating_logit` (every `nn.Linear` whose name contains `wg`, `vqa_infer.py` L157-165).
   - Upstream's `HookTool` overwrites its buffer on every call, so it keeps only the last decode step. The adapter accumulates all calls of one `generate`.
6. **Per-chain seeds.** `chain_seed(gen_seed, item_id, s)` replaces one global seed, so resumed and sharded runs reproduce. This matters because DeepSpeed's top-1 gate draws random numbers (`use_rts`) when experts overflow their capacity.

## Outputs (per record)

**Standard schema signals**
- `seg_emitted`
- `seq_logprob`
- `mean_token_entropy`: the `lower` estimator over the top-20, comparable with vLLM models
- `seg_token_prob`
- `seg_pred_iou`: the SAM-Med2D IoU head, which MedPLIB never supervised, so treat it as stale
- `router_entropy`
- `router_logits_path`: `router/<id>__<s>.npy`, float16 `(32 layers, n_gen, 2 experts)`; use `--router-save all` for every position

**Extra `x_` signals**

| Signal | Meaning |
|---|---|
| `x_seg_fallback` | the mask came from the no-`<SEG>` fallback |
| `x_mean_token_entropy_exact` | full-vocabulary entropy |
| `x_seg_token_prob_max` | largest P(`<SEG>`) over the steps |
| `x_seg_step`, `x_n_seg_tokens` | first `<SEG>` step and number of `<SEG>` tokens |
| `x_router_expert_frac` | fraction of top-1 assignments per expert |
| `x_router_seg_entropy`, `x_router_seg_margin` | routing entropy and top-1 margin at the step that emitted `<SEG>` |
| `x_mask_area_frac`, `x_mask_fg_mean_prob`, `x_mask_max_prob` | mask size and probabilities |
| `x_alt_threshold`, `x_alt_mask_path`, `x_alt_mask_area_frac` | the alternative-threshold mask (`masks_alt_t0.5/`; not scored by `benchmark/score.py`) |

Definitions are in `inference/lisa/segtoken.py` (shared by the three `<SEG>` adapters).

## Setup (GPU machine)

```bash
# 1. upstream code at the pinned commit
git clone https://github.com/ShawnHuang497/MedPLIB.git ~/src/MedPLIB
git -C ~/src/MedPLIB checkout 5ab54bcd72140a5e4aade727d713a46760da49e7

# 2. environment (exact pins, see environment.yml)
conda env create -f ~/reliable-grounding/inference/medplib/environment.yml
conda activate rg-medplib
pip install --no-deps -e ~/reliable-grounding

# 3. weights
# The HF repo stores every shard twice. transformers 4.31 loads the *.bin shards
# through pytorch_model.bin.index.json; there is no safetensors index, so the
# *.safetensors copies are never read. Download only the .bin shards (24 GB).
huggingface-cli download Huangxs/MedPLIB-7b-2e --revision 4720f90b5b38e18cf869c4d62815e5388bbc4e8d \
    --exclude "*.safetensors" --local-dir ~/weights/MedPLIB-7b-2e
huggingface-cli download openai/clip-vit-large-patch14-336 --local-dir ~/weights/clip-vit-large-patch14-336
# SAM-Med2D ViT-B (upstream --vision_pretrained). Official link: SAM-Med2D README → Google Drive
# https://drive.google.com/file/d/1ARiB5RkSsWmAB_8mqWnwDF8ZKTtFwsjl/view (unofficial HF mirror: schengal1/SAM-Med2D_model).
# It is needed to build the model; its weights are then replaced by the checkpoint's model.visual_model.* tensors.
#   -> ~/weights/sam-med2d_b.pth

# 4. images: fill the cache on the Mac (needs pyarrow + the parquet) and copy it over
#    (Mac)  python -m inference.common.images --cache-dir cache/images_released-grey
#    (Mac)  rsync -a cache/images_released-grey/ gpu:~/reliable-grounding/cache/images_released-grey/
```

## Run

```bash
cd ~/reliable-grounding
export MEDPLIB_REPO=~/src/MedPLIB SAM_MED2D_CKPT=~/weights/sam-med2d_b.pth TRANSFORMERS_OFFLINE=1
COMMON="--model-path ~/weights/MedPLIB-7b-2e --mm-vision-tower ~/weights/clip-vit-large-patch14-336 \
        --image-cache cache/images_released-grey --no-extract"

# smoke test: 20 clean items, greedy + 2 chains
python -m inference.medplib.run $COMMON --subset clean_shared_strict --limit 20 --k-samples 2 --run-id smoke

# full test split, greedy only (Table 2); mask_path is sigmoid > 0.1 as upstream
python -m inference.medplib.run $COMMON --run-id greedy-v1

# K = 8 sampled chains (agreement signal); resume with the same command after an interruption
python -m inference.medplib.run $COMMON --k-samples 8 --run-id k8-v1

# two GPUs: one process per GPU, same run directory (local disk), different shards
CUDA_VISIBLE_DEVICES=0 python -m inference.medplib.run $COMMON --k-samples 8 --run-id k8-v1 --shard 0/2 &
CUDA_VISIBLE_DEVICES=1 python -m inference.medplib.run $COMMON --k-samples 8 --run-id k8-v1 --shard 1/2 &

# the upstream launcher works as well (it sets the distributed env itself)
deepspeed --include=localhost:0 --master_port=64995 --module inference.medplib.run $COMMON --run-id greedy-v1

# dry run (no model; any machine)
python -m inference.medplib.run --dry-run --limit 5 --k-samples 2 --runs-dir /tmp/runs
```

Each run ends by validating itself against the schema and prints a JSON summary (`problems: []` means it passed).

Useful options:
- `--alt-threshold -1`: upstream threshold (0.1) only, no alternative mask. Do not change `--mask-threshold` for the Table 2 run: it must stay at MedPLIB's own rule.
- `--prompt-template {mecovqa,reasonseg,explicit-category,query}` or `--prompt-format "..."` with `{query}` and/or `{category}`.
- `--max-new-tokens` (upstream: 1024).
- `--router-save {answer,all,none}`.

**Prompt.** The default `mecovqa` uses MeCoVQA-G's grounding template "Please generate a mask that {X} in this image." The target {X} is replaced by "segments the answer to this question", so the target is never named.

```
"<query> Please generate a mask that segments the answer to this question in this image."
```

`--prompt-template explicit-category` is plan §4.7's explicit-category prompt (secondary prompt-robustness analysis only), MeCoVQA-G's own phrasing with the target named: `"Please generate a mask that segments the <category> in this image."`, where `<category>` is `items.jsonl` `category` with `_` replaced by a space. An item without a category becomes an error record. The sha256 of every adapter prompt over the 2,480 items is in the plan's manifest (`python -I -m inference.prompt_hashes`).

## GPU memory and runtime

These are **estimates** from `research_notes/.../baselines_compute.md` and have not been measured.

- **Memory, bf16:** about 26 GB peak (11.69B parameters; both experts stay resident); budget 32 GB. Use a 40/48 GB card.
- **Memory, quantized:** `--load-8bit` about 14–16 GB, `--load-4bit` about 9–11 GB.
- **Runtime, greedy, all 2,480 items:** about 1–2 h on a 48 GB card (L40S/A6000 class) and 0.7–1.5 h on an A100-80GB.
- **Runtime, K = 8:** about 3–6 h on a 48 GB card while answers stay short (MeCoVQA-G trained the model to answer a bare `<SEG>`). Each chain repeats the prefill (~650 prompt tokens).
  - Sampled chains that drift into long VQA-style text can approach the 1,024-token budget.
  - Measure 50 items first (`--limit 50 --k-samples 8`) and read `latency_s` and `x_n_gen_tokens`.

## Experimental 8-bit / 4-bit loading (`--load-8bit`, `--load-4bit`)

**Untested.** Use it only when no 40 GB+ card is available.

It implements the edits from `baselines_compute.md` §3.1:
1. Keep the router `wg` out of quantization; DeepSpeed's gate calls `self.wg.float()`.
2. Restate `lm_head` in the skip list, because in transformers 4.31 a user skip list replaces the default one.
3. Keep `visual_model`, `vision_tower`, `mm_projector`, `text_hidden_fcs` and `region_fea_adapter` in bf16.
4. Skip `model.to(...)`, which 4.31 rejects for quantized models. Instead, `device_map={"": gpu}` and an explicit bf16 cast of the unquantized modules.
5. Keep the DeepSpeed init.
6. Use bf16 compute for NF4.

Quantized runs are written under a different model name (`medplib-7b-2e-8bit` / `-4bit`). If you use them, report bf16-vs-quantized agreement on 100–200 items.

## Not verified (no GPU here)

- **Whether upstream `evaluate` at `5ab54bc` really crashes on the off-by-one.** Our analysis is from reading the code. Run upstream `vqa_infer.py --eval_seg` on two MeCoVQA-G items to confirm.
- **The adapter's handling:**
  - the `<SEG>`-mask cut;
  - router-hook shapes: the adapter asserts `positions == prompt + n_gen − 1` and fails loudly otherwise;
  - `lm_head(hidden)` equalling the generate scores under greedy decoding.
- **Loading:**
  - from_pretrained with `mm_vision_tower` passed as a kwarg (instead of editing `config.json`);
  - the deepspeed init without the launcher;
  - the 8-/4-bit path.
- **Environment:** the dependency set in `environment.yml` is not resolved or installed. It is upstream's pins reduced to the imported packages.
- **Runtime and memory:** all figures above are estimates.
