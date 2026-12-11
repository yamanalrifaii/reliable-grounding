# `inference.common`: shared adapter utilities

Every adapter (`inference/<model>/run.py`) uses this package to select items, load images, write the cached-prediction format (`schema/predictions.md`), resume, time, capture errors and compute token-entropy signals. It needs only **numpy and Pillow**, plus **pyarrow** when images must come out of the parquet. It never imports torch, transformers or vLLM, and it is Python 3.8+ syntax, so it imports in every model environment.

## Installing into a model environment

The project's `pyproject.toml` lists scipy/pandas/matplotlib for the analysis code. Model environments do not need them:

```bash
pip install --no-deps -e /path/to/reliable-grounding    # or: export PYTHONPATH=/path/to/reliable-grounding
pip install "numpy" "pillow"                            # usually already present
pip install "pyarrow"                                   # only if the image cache is not pre-filled
```

To avoid pyarrow on the GPU box, fill the image cache where the parquet lives and copy it over:

```bash
python -m inference.common.images --cache-dir cache/images_released-grey      # all 2,480 items, ~0.75 GB
rsync -a cache/images_released-grey/ gpu:reliable-grounding/cache/images_released-grey/
# on the GPU box: run.py ... --image-cache cache/images_released-grey --no-extract
```

Environment variables: `RG_ITEMS_PATH` (items.jsonl), `UMRG_PARQUET_DIR` (parquet shards), `RG_RUNS_DIR` (runs root, default `<project>/runs`), `RG_IMAGE_CACHE` (default `<project>/cache/images_released-grey`).

## Adapter skeleton

```python
import argparse
from inference.common import (
    add_common_args, setup_logging, select_from_args, image_cache_from_args, resolve_run_id,
    sample_indices_from_args, RunWriter, decoding_config, Prediction, run_loop, TokenLogprobs,
    DryRunModel,
)

MODEL = "lisa-7b-v1"

def main():
    ap = argparse.ArgumentParser(); add_common_args(ap); ap.add_argument("--model-path", ...)
    args = ap.parse_args(); setup_logging(args.log_level)
    items, cache = select_from_args(args), image_cache_from_args(args)
    model = DryRunModel(text_format="seg_token_angle", fail_prob=args.dry_run_fail_prob) if args.dry_run \
        else load_model(args)                              # heavy imports live inside load_model()

    def infer(item, sample_indices):                       # -> {sample_idx: Prediction}
        image = cache.load(item)                           # PIL, stored mode (RGB, R=G=B); convert as upstream does
        out = {}
        for s in sample_indices:
            ...                                            # upstream preprocessing, prompt, generate, parse, decode
            out[s] = Prediction(mask=mask_bool, text=text, seg_emitted=emitted,
                                signals={"seg_pred_iou": iou, **tl.signals(coord_markers=None)})
        return out

    with RunWriter.for_run(args.runs_dir, MODEL, resolve_run_id(args),
                           weights="xinlai/LISA-7B-v1@<revision>",
                           decoding=decoding_config(temperature=0.0, top_p=None, top_k=None,
                                                    max_new_tokens=512, K=args.k_samples),
                           logprob_top_k=20, entropy_estimator="lower",
                           shard=args.shard, dry_run=args.dry_run, resume=not args.no_resume,
                           retry_errors=not args.no_retry_errors, code_files=[__file__]) as writer:
        work = writer.pending(items, sample_indices_from_args(args))   # resume: skips finished keys
        run_loop(writer, work, infer, max_consecutive_errors=args.max_consecutive_errors)
```

`python -m inference.common.dryrun --limit 5 --k-samples 2 --runs-dir /tmp/runs` is a complete working example on the stub. Its `infer` covers parquet → cache → stub generation → OpenAI-format log-probs → parse → stub multimask segmentation → record, and it validates the run at the end.

## API

| Area | Names | Notes |
|---|---|---|
| Items | `load_items(path, subset=, modality=, group6=, sample=, seed=, limit=, shard=)`, `read_items`, `select_items`, `parse_shard`, `group6_of`, `GROUP6`, `MODALITY_TO_GROUP6`, `FLAG_KEYS` | Filters run in this order: subset → modality → group6 → sample → limit → shard. `subset` is a comma-separated AND of `flag`, `!flag`, `all` or `@ids.txt` (e.g. `clean_shared_strict`, `!umrg_train_same_volume,mis_scaled`). Shards are round-robin over the selection (`items[i::N]`). Unknown flags, modalities or groups raise. |
| Images | `ImageCache(cache_dir, parquet_dir, extract=True)`: `.path(item)`, `.load(item, mode=None)`, `.prefetch(items)`; `ParquetSource` | PNG bytes are written verbatim; `extra_info.id` is checked against `item_id` (`ItemMismatchError`). The last 2 row groups stay in memory, and writes are atomic. `extract=False` never touches the parquet (pre-filled or `colour-restored` dirs). |
| Writer | `RunWriter(run_dir, model=, run_id=, weights=, decoding=, image_variant=, logprob_top_k=, entropy_estimator=, notes=, extra_meta=, resume=, retry_errors=, shard=, dry_run=, code_files=)`, `RunWriter.for_run(runs_root, model, run_id, ...)` | `.pending(items, sample_indices)`, `.is_done(id, s)`, `.write(id, s, mask=, text=, pred_box=, pred_points=, seg_emitted=, signals=, latency_s=, error=)`, `.write_error(id, s, exc_or_msg, latency_s=)`, `.aux_path(id, s, "router", ".npy")`, `.discard_side_files(id, s, signals)`, `.finalize()`; also a context manager (finalizes and records `aborted: ...` on exceptions). |
| Reading / checking | `load_predictions(run_dir)`, `dedupe_records`, `validate_run(run_dir)`, `python -m inference.common.validate RUN_DIR...` | Duplicates resolve as: last successful record, else last error. |
| Driver | `run_loop(writer, work, infer_fn)`, `run_batched(writer, work, batch_fn, batch_size=)`, `Prediction`, `LoopStats` | `infer_fn(item, sample_indices) -> {s: Prediction}` or a list aligned with `sample_indices`. Exceptions become error records (traceback in `errors.log`). The loop aborts with `TooManyErrors` after N failing items in a row. A failing batch is retried item by item. |
| Masks / geometry | `to_bool_mask`, `resize_nearest(mask, (840, 840))`, `encode_mask_png`, `read_mask_png`, `upsample_logits(logits, (840, 840))`, `scale_box`, `scale_points`, `clip_box`, `box_out_of_image`, `box_from_mask` | Float masks are rejected: binarise with the upstream threshold first. Remove letterbox padding before resizing; non-square masks raise. `upsample_logits` is the numpy twin of SAM2's `F.interpolate(bilinear, align_corners=False)` for saved low-res logits. |
| Entropy | `TokenLogprobs.from_openai(content)`, `.from_vllm(logprobs, token_ids)`, `.from_logits(logits, token_ids, k)`; `.signals(estimator="lower", coord_markers=("<answer>", "</answer>"))`, `.entropies()`, `.mean_entropy(idx)`, `.seq_logprob()`, `.slice()`; `entropy_from_topk`, `entropy_from_logits`, `coordinate_token_indices`, `span_token_indices` | See "Entropy truncation" below. |
| Stub | `DryRunModel(seed, top_k, text_format="medreasoner" \| "seg_token" \| "seg_token_angle" \| callable, out_hw=(256, 256), fail_prob, no_answer_prob, oob_prob, empty_mask_prob)`: `.generate(item, s)` returns `StubGeneration` (`.text`, `.token_logprobs`, `.openai_content()`, `.vllm_logprobs()`, `.box`, `.points`, `.emitted`); `.segment(item, s, box=, points=)` returns `StubSegmentation` (`.masks` (3, h, w), `.iou_predictions`, `.best()`); `.maybe_fail(item, s)` | Deterministic per (seed, item_id, sample_idx). It injects parse failures, out-of-frame boxes (scaled like the U-MRG bug) and empty masks. |
| Runtime | `Timer`, `format_exception`, `ErrorBudget`, `Progress`, `collect_env`, `detect_gpu` | `meta.json` gets `env` (python/torch/transformers/vllm + others) and `gpu` automatically, without importing torch. |
| CLI | `add_common_args(parser)`, `select_from_args`, `image_cache_from_args`, `sample_indices_from_args`, `resolve_run_id`, `setup_logging` | Options: `--items --subset --modality --group6 --sample --seed --limit --shard --image-cache --parquet-dir --no-extract --runs-dir --run-id --k-samples --no-greedy --no-resume --no-retry-errors --max-consecutive-errors --log-level --dry-run --dry-run-fail-prob`. |

## Conventions the writer enforces

- **Record fields** are exactly the schema's, written in schema order. `signals` always contains every standard key (null if absent); extra keys need an `x_` prefix.
- **Automatic fields:**
  - `box_out_of_image` is filled from `pred_box` (a coordinate below 0 or above 840).
  - NaN/inf in signals become `null`.
  - numpy types are converted.
- **Validation before writing:** malformed boxes, points, signals or latencies raise before anything is written. In `run_loop` they become `InvalidPrediction` error records.
- **No mask:** `mask=None` gives `mask_path: null, mask_empty: true`. An all-zero mask is written and gets `mask_empty: true`.
- **Side files:** write them with `writer.aux_path(item_id, s, subdir, suffix)` and put the relative path in a signal named `router_logits_path` or `x_<name>_path`. Such values must be relative paths inside the run (or null), and `validate_run` checks that the files exist. Error records have no side files: if a chain fails after writing some, delete them with `writer.discard_side_files(item_id, s, signals)` (it touches only that record's own `aux_path` files). `run_loop`/`run_batched` do this for predictions the writer rejects (`InvalidPrediction`).
- **Masks** are any resolution with the image's aspect. The writer resizes them nearest-neighbour to 840×840 and stores them as `L` PNG with values 0/255 at `masks/<item_id_safe>__<sample_idx>.png`.
- **Safe names** come from a `SafeNamer` over *all* benchmark ids, so a filename never depends on the subset. The schema's collision rule (`__<sha1[:8]>`) applies to every member of a colliding group. The real 2,480 ids have no collisions; 660 ids are rewritten.
- **`latency_s`** is the call's wall-clock time divided by the records it produced (e.g. `n=K` chains), unless `Prediction.latency_s` is set.
- **Resume:**
  - Keys with a successful record are skipped.
  - Error-only keys are retried; disable this with `--no-retry-errors`.
  - Reopening a run with different weights, decoding, top-k, image variant, estimator or dry-run flag raises `MetaMismatchError`.
  - Dry and real records can never mix in one run.
- **Shards** (`--shard i/N`) may run as concurrent processes on one run directory on a local filesystem, under a shared `flock`. On NFS, use one `run_id` per shard.

## Entropy truncation (what to say in the paper)

Engines expose only the top-k log-probs per step (vLLM's server caps `top_logprobs` at 20). With observed probabilities `p_1 ≥ … ≥ p_m` (top-k, plus the sampled token if it fell outside), tail mass `r = 1 − Σp_i`, and `c` = the k-th largest observed probability (every unobserved token has `p ≤ c`):

| Estimator | Definition | Properties |
|---|---|---|
| `lower` (default) | `−Σ p_i log p_i` plus the least-entropy placement of `r` into tokens `≤ c` (`⌊r/c⌋` tokens at `c`, one with the remainder) | The tightest lower bound given the top-k. Exact when the top-k covers all mass. Keeps growing as the distribution flattens. |
| `renorm` | entropy of the top-k renormalised | `≤ log m`. Not a bound in either direction. |
| `partial` | `−Σ p_i log p_i` over observed tokens | A loose lower bound that *falls* for very flat distributions; for comparison only. |
| `upper` | `partial − r log(r / (V − m))` | Needs `vocab_size`. |
| `exact` | full-vocabulary entropy | Only from `TokenLogprobs.from_logits` (HF). |

Units are nats. Pass `k` (or let `TokenLogprobs` infer it) so `c` excludes an appended sampled token. vLLM 0.8.5 (V1) returns log-probs of the **raw, untempered** model distribution. HF `output_scores` are **post-processor** scores, which equal raw logits under greedy decoding without penalties. Record `logprob_top_k` and `entropy_estimator` in the writer; they go to `meta.json` (`x_entropy_estimator`). `coord_token_entropy` averages over tokens that carry digits inside `[...]` within the last `<answer>…</answer>` (MedReasoner's `{"bbox": [...], "points_1": [...], "points_2": [...]}`), so the `1`/`2` in key names are excluded.
