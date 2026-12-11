# MedSAM2 oracle-box adapter

MedSAM2 receives a box drawn from the ground-truth mask instead of a reasoner's prediction. This is the best-case reference for the reasoner → MedSAM2 pipeline: the gap between this run and MedReasoner separates reasoning error from segmenter error. The segmenter is identical to the one in `inference/medreasoner`:
- the same `MedSAM2_latest.pt` (`wanglab/MedSAM2` @ `e4a6f35e…`);
- the same vendored `sam_zoo/sam2` code and config (`PRIS-CV/MedReasoner` @ `920fc2c`, `image_size` 1024);
- the same build and `predict` call (`eval/statistic.py` L44-L54, L196, L211-L217).

| `--prompt` | Model name | Prompt (840 frame) | statistic.py analogue |
|---|---|---|---|
| `box` (default) | `medsam2-oracle-box` | `items.gt_box_from_mask`, the GT mask's inclusive tight box (default `--box-source`, as `benchmark/README.md` §2 prescribes). `--box-source gt_box` uses the corrected target box instead. The two differ by at most 1 px per corner on 2,479 items and by 2 px on one Kvasir item (`cju77vvcwzcm50850lzoykuva`). | box only, L211-L217 |
| `box+points` | `medsam2-oracle-boxpoints` | the box (same `--box-source`) + `gt_points` | joint, L220-L226 |
| `points` | `medsam2-oracle-points` | `gt_points` | points only, L202-L208 |

**Outputs.**
- MedSAM2 is called with `multimask_output=True` (upstream's default), and the mask with the highest predicted IoU is kept.
- The record holds that mask.
- Signals:
  - `seg_pred_iou`: the kept mask's predicted IoU;
  - `seg_multimask_ious`: all 3 predicted IoUs;
  - `x_seg_object_score_logit`: the decoder's object score, read by a forward hook;
  - `x_box_source`: which box was used.
- `pred_box` and `pred_points` are the prompts actually used.
- Only `sample_idx` 0 is produced: the model is deterministic, so `--k-samples` must stay 0.
- Prompt and box source are stored in `meta.json["decoding"]`, so a run directory cannot mix them.

## Setup

Use the MedReasoner environment (`inference/medreasoner/README.md`, "Setup"), or the minimal `requirements.txt` here with the same pins:

```bash
conda create -n rg-medsam2 python=3.10 -y && conda activate rg-medsam2
pip install -r inference/medsam2_oracle/requirements.txt
pip install --no-deps -e .                       # or: export PYTHONPATH=$PWD
git clone https://github.com/PRIS-CV/MedReasoner.git third_party/MedReasoner
git -C third_party/MedReasoner checkout 920fc2cf09f3620fcd33bdc62ba5db7d538b5662
huggingface-cli download wanglab/MedSAM2 MedSAM2_latest.pt --revision e4a6f35edd7e091619cbc0750f462f1574e23955 --local-dir weights/MedSAM2
export RG_SAM2_ROOT=$PWD/third_party/MedReasoner/sam_zoo
export RG_MEDSAM2_CKPT=$PWD/weights/MedSAM2/MedSAM2_latest.pt
```

## Run

```bash
COMMON="--image-cache cache/images_released-grey --no-extract"
python -m inference.medsam2_oracle.run --dry-run --limit 5 --runs-dir /tmp/rg-runs $COMMON      # no model
python -m inference.medsam2_oracle.run --run-id full $COMMON                                       # oracle box (GT mask box)
python -m inference.medsam2_oracle.run --run-id full --prompt box+points $COMMON                  # optional
python -m inference.medsam2_oracle.run --run-id full-targetbox --box-source gt_box $COMMON         # optional
python -m inference.common.validate runs/medsam2-oracle-box/full
```

## Expected GPU memory and runtime (estimates, not measured)

- **Memory:** about 1–2 GB. The model has about 39M parameters, plus the encoder activations at 1024 px.
- **Runtime:** one encoder pass and one decoder call per item, so the 2,480 items take well under 0.2 h on any recent GPU.

## Not verified without a GPU

`build_sam2`, `SAM2ImagePredictor.set_image` and `.predict`, and the object-score hook were not run here. The dry run covers item selection, prompt construction, image loading, best-mask selection, writing and validation.

**Sanity check on GPU:** the oracle-box Dice should clearly exceed MedReasoner's 37.78.
