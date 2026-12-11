# LISA-7B-v1 adapter

`python -m inference.lisa.run` writes `runs/lisa-7b-v1/<run_id>/` in the cached-prediction format (`schema/predictions.md`).

- **Weights:** HF [`xinlai/LISA-7B-v1`](https://huggingface.co/xinlai/LISA-7B-v1) at `43c754eef75871fcc11c84d3930a402f7b0a754f`.
- **Code:** [JIA-Lab-research/LISA](https://github.com/JIA-Lab-research/LISA) (formerly `dvlab-research/LISA`) at `3cb2d4301f1af4691bd4f3938335ef06e76f155a`. The adapter imports the model classes, the conversation templates, `tokenizer_image_token`, the SAM transforms and `chat.preprocess` from a checkout of that commit.
- **Status:** dry run tested on CPU. **The real path has never been executed** (no GPU here).

`segtoken.py` in this folder holds the machinery shared by the three `<SEG>`-token adapters (LISA, MedPLIB, Citrus-V):
- prompt templates;
- sampling and seeds;
- token and mask signals;
- the record writer glue;
- the shared driver;
- the dry-run stubs.

It belongs in `inference/common` once that package can be changed.

## What it mirrors

| Step | Upstream (`3cb2d43`) | Adapter |
|---|---|---|
| Tokenizer | `use_fast=False`, `model_max_length=512`, `pad = unk`, `[SEG]` id (`chat.py` L71-79) | same |
| Model | `LISAForCausalLM.from_pretrained(..., vision_tower=openai/clip-vit-large-patch14, seg_token_idx, bf16)`, config token ids, `initialize_vision_modules`, `.bfloat16().cuda()`, `CLIPImageProcessor`, `ResizeLongestSide(1024)` (L82-152) | same calls. `--load-in-8bit/4bit` mirror chat.py's options (L89-112). |
| Prompt | `conv_templates['llava_v1']`, `<im_start><image><im_end>`, empty assistant turn (L155-168). The question uses LISA's ReasonSeg evaluation template for sentence queries, `"<image>\n {sent} Please output segmentation mask."` (`utils/dataset.py` `ValDataset` L394-399). | same; checked against `build_prompt()` for every item |
| Images | `cv2.imread`→RGB, CLIP processor on the full image, SAM `ResizeLongestSide(1024)` + `chat.preprocess` (normalise, bottom-right pad) (L175-206) | same functions |
| Decoding | `LISAForCausalLM.evaluate` (`model/LISA.py` L345-427). Generation runs without a KV cache (the config sets `use_cache=False`, L112), so the last step's final hidden states span the sequence. Then the 255-position image hack (L367-375), `text_hidden_fcs`, SAM ViT-H decoder (`multimask_output=False`), `postprocess_masks` to 840×840. | an instrumented copy calling the same modules |
| Mask | `pred_mask > 0` (`chat.py` L231), i.e. sigmoid > 0.5 | `logits > 0` at the default 0.5; `sigmoid > t` otherwise |
| No `[SEG]` | no mask (`chat.py` skips empty `pred_masks`) | `mask_path: null`, `seg_emitted: false` |
| Several `[SEG]` | chat.py saves the first | `--multi-seg first` (default) or `union` |

**Differences from upstream:**
- Sampled chains 1..K (upstream decodes greedily).
- Per-chain seeds.
- Token statistics from the raw logits `lm_head(final hidden state)` of each step.
- The decoder's IoU prediction is kept as `seg_pred_iou`. LISA never trained it (no IoU loss), so it is a stale head.

## Setup (GPU machine)

```bash
git clone https://github.com/JIA-Lab-research/LISA.git ~/src/LISA
git -C ~/src/LISA checkout 3cb2d4301f1af4691bd4f3938335ef06e76f155a

python3.10 -m venv ~/envs/rg-lisa && . ~/envs/rg-lisa/bin/activate
pip install -r ~/reliable-grounding/inference/lisa/requirements.txt
pip install --no-deps -e ~/reliable-grounding

# weights: 16.1 GB of .bin shards (SAM ViT-H is inside the checkpoint) + the CLIP-L/14 tower
huggingface-cli download xinlai/LISA-7B-v1 --revision 43c754eef75871fcc11c84d3930a402f7b0a754f --local-dir ~/weights/LISA-7B-v1
huggingface-cli download openai/clip-vit-large-patch14 --local-dir ~/weights/clip-vit-large-patch14

# images: pre-filled cache from the Mac (see inference/common/README.md)
```

## Run

```bash
cd ~/reliable-grounding
export LISA_REPO=~/src/LISA TRANSFORMERS_OFFLINE=1
COMMON="--model-path ~/weights/LISA-7B-v1 --vision-tower ~/weights/clip-vit-large-patch14 \
        --image-cache cache/images_released-grey --no-extract"

python -m inference.lisa.run $COMMON --subset clean_shared_strict --limit 20 --k-samples 2 --run-id smoke
python -m inference.lisa.run $COMMON --run-id greedy-v1                 # full test split, greedy
python -m inference.lisa.run $COMMON --k-samples 8 --run-id k8-v1       # + 8 sampled chains (resumable)
python -m inference.lisa.run --dry-run --limit 5 --k-samples 2 --runs-dir /tmp/runs   # no model
```

**Note on `--vision-tower`:** it may be a local directory. `chat.py` passes it to `from_pretrained`, where it overrides `config.vision_tower`. `LISAForCausalLM` copies that value to `mm_vision_tower` (`LISA.py` L137-138), so both the CLIP tower and `CLIPImageProcessor.from_pretrained(model.config.vision_tower)` load from it.

**Prompt templates:**
- The default `reasonseg` is LISA's own reasoning-segmentation prompt.
- `--prompt-template mecovqa` uses the MedPLIB-style instruction, for a like-for-like comparison with MedPLIB.
- `--prompt-template explicit-category` names the target (`"Please generate a mask that segments the <category> in this image."`, plan §4.7). The plan runs it for MedPLIB only; LISA accepts it because the template code is shared.
- `--prompt-format "..."` takes a custom instruction with `{query}` and/or `{category}`.

## GPU memory and runtime

These are **estimates** and have not been measured.

- **Memory:** about 18–19 GB peak in bf16 (8B parameters including SAM ViT-H at 1024 px), so a 24 GB card works.
- **Runtime, greedy, all 2,480 items:** about 0.7–1.5 h on a 48 GB card.
  - Generation has no KV cache (upstream behaviour), so every new token re-runs the full ~330-token forward, CLIP included.
  - This is cheap for the usual `"Sure, it is [SEG]."` answers and quadratic for long ones.
- **Runtime, K = 8:** roughly 4–9 × the greedy time, depending on how long the sampled answers get.
  - Measure 50 items first, using `latency_s` and `x_n_gen_tokens`.
  - Consider a smaller `--max-new-tokens` for that run if needed. It is recorded in `meta.json`, so do not mix values within one run.

## Not verified (no GPU here)

- **Upstream behaviour:**
  - that generation indeed runs without a KV cache (the adapter falls back to concatenating per-step states if it does use one);
  - the 255-position alignment check.
- **The adapter's computations:** `lm_head(hidden)` logits as token statistics.
- **Loading:** the 8-/4-bit options.
- **Environment:** the dependency set in `requirements.txt` is not installed or resolved here.
- **Runtime and memory:** all figures above are estimates.
