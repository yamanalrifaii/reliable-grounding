# BiomedParse v1 oracle-text adapter

BiomedParse v1 is told the target's name: the oracle category text, mapped to BiomedParse's own vocabulary. It returns a mask and its built-in presence p-value, a ready-made non-LLM abstention signal. The adapter runs only on items whose category BiomedParse was trained to segment.

| | |
|---|---|
| Weights | `microsoft/BiomedParse` @ `e473e5b2b1a3f44649734afd3dc7cf1770aaa9e2`: `biomedparse_v1.pt` (1.8 GB, sha256 `66716517…17dc`) and `target_dist.json` (git blob `2b927675…8406`). The repo is gated with automatic approval: accept the terms while logged in |
| Code mirrored | `microsoft/BiomedParse` @ `db5c10782dab2377db4f68bbc03f71c54572e51b` (`example_prediction.py`, `inference_utils/`) |
| Model name in `runs/` | `biomedparse-oracle-text` |
| Stack | Python 3.9.19, pytorch 2.4.0 + cu124, transformers 4.34.0, detectron2-xyz (`environment.yml`) |

## Mapping and coverage

`vocab.py` defines the mapping. `category_map.csv` (one row per modality × category × source dataset) and `coverage.md` are generated from `benchmark/items.jsonl`:

```bash
python -m inference.biomedparse_oracle.vocab --write     # regenerates both files; prints the summary
```

| Tier | Rule | Items |
|---|---|---|
| exact | BiomedParse-family items keep BiomedParseData's mask name `<image>_<MODALITY>_<SITE>_<target>_<nnn>.png`. The trained target name, site and modality are read back from the id, for example `left heart ventricle` or BiomedParse's own spelling `public symphysis` | 1,531 |
| synonym | Same structure under another name, in a modality where BiomedParse has that target (`SYNONYMS`, 23 pairs). Examples: WORD `kidney_left` → `left kidney` (CT abdomen), CHAOS `liver` → `liver` (MRI abdomen), Kvasir/CVC `polyp`, PH2 `skin_lesion` → `lesion` | 279 |
| none (not run) | No BiomedParse target. This covers head-and-neck CT, CT cardiac chambers, CT colon/intestine/rectum/femur, surgical instruments, stroke/MS/PI-CAI/vestibular-schwannoma MRI, ICH and PET lesions, lung vessels and the prostate-cancer tile. It also covers the breast-US volumes, whose BiomedParse targets are only `benign tumor` / `malignant tumor` | 670 |

**Coverage.**
- 1,810 of 2,480 items (73.0%).
- 732 of 774 in `clean_shared_strict` (94.6%).
- By group6: CT 47%, MRI 84%, XR+MG 100%, ENDO+DERM+FUNDUS+OCT 68%, PATH 99%, US 82%.

**The p-value.** It needs a `(modality-site key, target)` entry in `target_dist.json`.
- With the GitHub LFS copy, 1,303 covered items have one.
- The runtime file is the HF copy at the pinned revision. It is a different file (11,739 vs 11,183 bytes), so each run records its own count in `meta.json["x_pvalue_coverage"]`.
- Items without an entry still get a mask; their `presence_pvalue` is null.
- One mapping is an assumption: BiomedParseData's `CT_liver` images of `liver` (liver window) are scored against `CT-Abdomen / "liver (non abdomen window)"`.

## What is mirrored (BiomedParse @ `db5c107`)

| Step | Upstream | Here |
|---|---|---|
| Build | `example_prediction.py` L13-L22: `load_opt_from_config_files(["configs/biomedparse_inference.yaml"])`, `init_distributed`, `BaseModel(...).from_pretrained(ckpt).eval().cuda()`, `get_text_embeddings(BIOMED_CLASSES + ["background"], is_eval=True)` | `model.BiomedParseV1`. It changes into the checkout, because upstream uses CWD-relative paths |
| Prompt | Official examples use the bare target name (`'neoplastic cells'`); training sentences are `f"{target} in {site} {modality}"` (`biomedparse_datasets/create-customer-datasets.py` L56-L68) | `--prompt-style target` (default) or `target_site_modality` |
| Inference | `image.convert('RGB')`; `interactive_infer_image(model, image, [prompt])` (`inference_utils/inference.py` L37-L78: 1024 bicubic resize, then sigmoid probability at the original size) | same call, one prompt per item |
| Mask | `pred > 0.5` (`example_prediction.py` L44) | same threshold |
| p-value | `check_mask_stats(np.array(image), pred*255, modality_type, prompt)` (`output_processing.py` L8-L29) | same call. `get_target_dist` (L91-L94) re-downloads from HF `main` on every call, so it is replaced by the pinned file, loaded once |

**Signals:**
- `presence_pvalue`;
- `x_mask_prob_mean` (mean probability inside the mask, the first `mask_stats` statistic) and `x_mask_prob_max`;
- `x_bp_prompt`, `x_bp_tier` and `x_pvalue_key`.

Only `sample_idx` 0 is produced, because the model is deterministic.

## Setup (GPU machine, linux-64)

The BiomedParse environment uses Python 3.9. The project's `pyproject.toml` says `requires-python >= 3.10`, so `pip install -e .` refuses to install there. Use `PYTHONPATH` instead (the adapter code is 3.8+ compatible).

```bash
cd /path/to/reliable-grounding
conda env create -f inference/biomedparse_oracle/environment.yml && conda activate rg-biomedparse
export PYTHONPATH=$PWD

# Upstream code. It is imported from the checkout; nothing is installed from it.
git clone https://github.com/microsoft/BiomedParse.git third_party/BiomedParse
git -C third_party/BiomedParse checkout db5c10782dab2377db4f68bbc03f71c54572e51b

# Gated weights: accept the terms on https://huggingface.co/microsoft/BiomedParse, then
huggingface-cli login
huggingface-cli download microsoft/BiomedParse biomedparse_v1.pt target_dist.json config.yaml \
    --revision e473e5b2b1a3f44649734afd3dc7cf1770aaa9e2 --local-dir weights/BiomedParse
export RG_BIOMEDPARSE_ROOT=$PWD/third_party/BiomedParse
export RG_BIOMEDPARSE_CKPT=$PWD/weights/BiomedParse/biomedparse_v1.pt
export RG_BIOMEDPARSE_TARGET_DIST=$PWD/weights/BiomedParse/target_dist.json
```

Fill the image cache on the Mac and copy it over (see `inference/common/README.md`), so the GPU environment needs no pyarrow.

## Run

```bash
COMMON="--image-cache cache/images_released-grey --no-extract"
python -m inference.biomedparse_oracle.run --dry-run --limit 5 --runs-dir /tmp/rg-runs $COMMON   # no model
python -m inference.biomedparse_oracle.run --run-id full $COMMON                                  # 1,810 covered items
python -m inference.biomedparse_oracle.run --run-id full-sentence --prompt-style target_site_modality $COMMON  # optional
python -m inference.common.validate runs/biomedparse-oracle-text/full
```

`--tiers exact` restricts the run to items whose name comes from the item id.

## Expected GPU memory and runtime (estimates, not measured)

- **Memory:** about 0.45B parameters; at most ~5 GB at batch 1 and 1024 px.
- **Runtime:** one forward pass per item; the 1,810 items take ≤ 0.2 h.
- **CPU cost:** the p-value's K-S tests are negligible.

## Not verified without a GPU

The following were not run here:
- building BiomedParse (detectron2-xyz, the CUDA-only `interactive_infer_image` with its hard-coded `.cuda()`);
- `check_mask_stats` against the HF `target_dist.json` (gated, not downloadable without an account);
- whether the bare-name prompt beats the sentence form.

The dry run covers mapping, selection, image loading, thresholding, writing and validation.
