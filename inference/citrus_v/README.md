# Citrus-V-8B adapter: CONDITIONAL baseline

> **Conditional.** Citrus-V does not enumerate its segmentation training data. The paper (§3.2.3, §5.1.2) names MeCoVQA-G+ (re-annotated MeCoVQA-G, i.e. SA-Med2D slices) plus unnamed public-CT pseudo-labels. U-MRG test contamination therefore cannot be ruled out, and no clean subset can be defined for this model (`research_notes/Reliable grounding paper checks/umrg_bug_and_contamination.md`).
>
> Report Citrus-V as "contamination unknown", in a separate block of every table, or drop it. Ask the authors for the training lists before using it in a headline comparison. Every run records this in `meta.json` (`x_conditional_baseline`).

`python -m inference.citrus_v.run` writes `runs/citrus-v-8b/<run_id>/` in the cached-prediction format.

- **Weights:** HF [`jdh-algo/Citrus-V-8B-v1.0`](https://huggingface.co/jdh-algo/Citrus-V-8B-v1.0) at `12f7d7f676c23ca87177cf44898e62957a03ebff`. That is Qwen2.5-VL-7B plus a fully fine-tuned SAM2-L inside the checkpoint, 17.1 GB of safetensors. The documented workflow (below) downloads it to a local `--model-path`. With the default HF id, the adapter passes `use_hf=True` and that revision to ms-swift and sets `USE_HF=1` if unset. Without that, ms-swift would look the id up on ModelScope, where the repo does not exist.
- **Code:** [jdh-algo/Citrus-V](https://github.com/jdh-algo/Citrus-V) at `d3bb13da835e0eb4f079fdec0d1dd3576c8b9a68`. That repo is an ms-swift fork; the official inference script is `projects/inference.py`.
- **Status:** dry run tested on CPU. **The real path has never been executed.**

## What it mirrors (`d3bb13d`)

**Environment and engine**
- Environment variables `MAX_PIXELS=65535`, `VIDEO_MAX_PIXELS=50176`, `FPS_MAX_FRAMES=12` (`projects/inference.py` L17-20; the README deploy command uses the same values).
- Template `citrus_v_infer` with `max_length=2048`, and `PtEngine(model, max_batch_size=1)` (L22-29).

**Request**
- `InferRequest(messages=[{"role": "user", "content": "<image>\n<instruction>"}], images=[path])`.
- `RequestConfig(max_tokens=1024, temperature=0)` (L146-166).
- The template resizes the image with `qwen_vl_utils.fetch_image` under `MAX_PIXELS`: 840×840 becomes **252×252**, i.e. 81 visual tokens (`template/citrus.py` L98-129).
- SAM2 receives *that resized image*, resized again to 1024 with Lanczos (`DirectResize`, L389-403).

**Masks**
1. The `[SEG]` token's own hidden state (`get_seg_hidden_states`, `citrus_v_transformers.py` L620-626).
2. `seg_projector`.
3. SAM2 `get_sam2_embeddings` + `inject_language_embd` (`sam2_train.py` L84-147).
4. 256×256 low-res logits, thresholded at `sigmoid > 0.5` (L537-547).
5. One mask per `[SEG]`; the official script merges them (L114-126), which is `--multi-seg union`, the default.

**`MAX_PIXELS` mismatch.** Training used `MIN_PIXELS=200704 MAX_PIXELS=1003520`, which keeps 840×840 at full size. The official inference setting of 65535 is far smaller. The default follows the official inference. Run `--max-pixels 1003520 --min-pixels 200704 --run-id trainres` on a subset as a sensitivity check.

## Decode modes

**`--decode-mode single-pass`** (default; required for K > 0)
- One `mllm.generate` call with the request's generation config, stop words, `output_hidden_states` and `output_logits`. Then the upstream mask path runs on *that* chain's hidden states.
- Text, `[SEG]` presence, mask and token statistics describe one chain.
- The SAM2 IoU predictions and object score (`x_seg_object_prob`) are kept; upstream discards them. Both heads were trained without IoU or object losses (`config.json` lists mask and Dice losses only), so they are probably stale.
- SAM2 runs with multimask output for these language-only prompts (`sam2_hiera_l.yaml` L99, L113-114; `_use_multimask`) and keeps the candidate with the highest predicted IoU (`architectures/sam2_base.py` L244-249). `seg_pred_iou` is that kept candidate's IoU; `seg_multimask_ious` holds all three. Both refer to the first `[SEG]`.

**`--decode-mode official`** (greedy only; a fidelity check)
- Calls `engine.infer` exactly as `projects/inference.py` does.
- Upstream `CitrusV.generate` (L487-563) generates **twice**:
  - Pass 1 uses the request config and only decides whether `[SEG]` occurs.
  - Pass 2 calls `mllm.generate` *without* the request kwargs (`deepcopy_generate_kwargs(useargs=False)`, `vlm_utils/utils.py` L3-23). It supplies the returned text and masks.
- The model's `generation_config.json` sets no `max_new_tokens`. By our reading, pass 2 could therefore stop at the default `max_length` of 20, or raise `ValueError` in transformers 4.52 once the prompt is longer than 20 tokens. That is unverified.
- Token statistics are null in this mode.
- If official mode errors, that is the finding: use single-pass, which equals what pass 2 was meant to compute under greedy decoding.

**`[SEG]` emitted as the very last token** (budget exhausted): it has no hidden state, upstream as well. The record gets `seg_emitted=true`, `mask_path=null` and `x_seg_decoded=false`.

## Setup (GPU machine)

```bash
git clone https://github.com/jdh-algo/Citrus-V.git ~/src/Citrus-V
git -C ~/src/Citrus-V checkout d3bb13da835e0eb4f079fdec0d1dd3576c8b9a68

python3.10 -m venv ~/envs/rg-citrus && . ~/envs/rg-citrus/bin/activate
pip install -r ~/reliable-grounding/inference/citrus_v/requirements.txt   # = upstream requirements_citrus.txt
pip install -e ~/src/Citrus-V                                             # its ms-swift fork (README step 4)
pip install flash-attn==2.7.3 --no-build-isolation                        # optional (README step 3)
pip install --no-deps -e ~/reliable-grounding

huggingface-cli download jdh-algo/Citrus-V-8B-v1.0 --revision 12f7d7f676c23ca87177cf44898e62957a03ebff \
    --local-dir ~/weights/Citrus-V-8B-v1.0
```

`config.json` names the SAM2 config by an absolute path on the authors' machine (`grounding_encoder_config.cfg_path`). `SAM2TrainRunner` uses only its basename (`sam2_hiera_l`) with Hydra's config search path, so no edit should be needed. That is unverified; if Hydra cannot find it, point `cfg_path` at `~/src/Citrus-V/architectures/third_parts/sam2/sam2_configs/sam2_hiera_l.yaml`.

## Run

```bash
cd ~/reliable-grounding
export CITRUS_V_REPO=~/src/Citrus-V
COMMON="--model-path ~/weights/Citrus-V-8B-v1.0 --image-cache cache/images_released-grey --no-extract"

python -m inference.citrus_v.run $COMMON --subset clean_shared_strict --limit 20 --k-samples 2 --run-id smoke
python -m inference.citrus_v.run $COMMON --subset clean_shared_strict --limit 20 --decode-mode official --run-id official-check
python -m inference.citrus_v.run $COMMON --run-id greedy-v1
python -m inference.citrus_v.run $COMMON --k-samples 8 --run-id k8-v1
python -m inference.citrus_v.run --dry-run --limit 5 --k-samples 2 --runs-dir /tmp/runs   # no model
```

Compare `smoke` and `official-check` on the 20 shared greedy records (text, `seg_emitted`, Dice between masks) before the full run.

**Prompt.** The default `mecovqa` template matches MedPLIB's grounding instruction (Citrus-V trained on MeCoVQA-G+): `"<image>\n<query> Please generate a mask that segments the answer to this question in this image."`. `--prompt-template reasonseg` uses the LISA-style instruction instead, and `--prompt-template explicit-category` the explicit-category prompt of plan §4.7 (shared template code; the plan does not run it for Citrus-V).

## GPU memory and runtime

These are **estimates** and have not been measured.

- **Memory:** about 19–21 GB peak in bf16. With 81 visual tokens at `MAX_PIXELS=65535` it is lower, around 18 GB. Use a 24 GB card or larger.
- **Runtime, greedy, all 2,480 items:** about 0.7–1.5 h on a 48 GB card.
- **Runtime, K = 8:** about 4–8 h. Every chain repeats the prefill, while the SAM2 image embedding is computed once per item.
- Measure 50 items first.

## Not verified (no GPU here)

**Swift internals.** The single-pass mode reuses private engine methods:
- `PtEngine._prepare_generation_config`
- `PtEngine._add_stop_words`
- `InferEngine.set_default_max_tokens`
- `Template.encode`, `data_collator`, `pre_forward_hook` and `prepare_generate_kwargs`

They exist at `d3bb13d`, but their behaviour was only read, not run.

**transformers 4.52.**
- `generate(..., output_logits=True)` returning raw logits per step;
- the hidden-state concatenation length (prompt + n − 1).

**Upstream behaviour.**
- The official two-pass behaviour, including the `max_length` question above.
- Hydra config resolution for SAM2.

**Environment.** The upstream pins in `requirements.txt` are copied, not resolved.

**Runtime and memory.** All figures above are estimates.
