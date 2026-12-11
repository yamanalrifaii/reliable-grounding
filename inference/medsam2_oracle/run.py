"""MedSAM2 prompted with the box drawn from the ground-truth mask -> cached predictions (deterministic, K = 0).

Segmenter: frozen ``MedSAM2_latest.pt`` built and called exactly as in
PRIS-CV/MedReasoner @ 920fc2c ``eval/statistic.py`` (L44-L54 build; L196
``set_image(np.array(image))``; L211-L217 box-only ``predict`` with the
default ``multimask_output=True``, keeping ``masks[np.argsort(scores)[::-1][0]]``).
See :mod:`inference.medreasoner.medsam2`.

Prompt (``--prompt``):

* ``box`` (default, model ``medsam2-oracle-box``): the box drawn from the true
  mask, ``items.gt_box_from_mask`` (inclusive tight box, 840 frame), as
  ``benchmark/README.md`` section 2 prescribes for this baseline.
  ``--box-source gt_box`` uses the corrected released target box instead. The
  two differ by at most 1 px per corner on 2,479 of 2,480 items and by 2 px on
  one (Kvasir ``cju77vvcwzcm50850lzoykuva``).
* ``box+points`` (``medsam2-oracle-boxpoints``): the box (same
  ``--box-source``) + ``gt_points``, like statistic.py L220-L226 with the
  oracle prompts.
* ``points`` (``medsam2-oracle-points``): ``gt_points`` only (L202-L208).

The box source and prompt are part of ``meta.json["decoding"]``, so a run
directory can never mix them. Signals: ``seg_pred_iou`` (kept mask's
predicted IoU), ``seg_multimask_ious`` (all three), ``x_seg_object_score_logit``
(decoder object score, read by a forward hook), ``x_box_source``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from inference.common.cli import (
    add_common_args, image_cache_from_args, resolve_run_id, sample_indices_from_args, select_from_args,
    setup_logging,
)
from inference.common.dryrun import DryRunModel
from inference.common.items import Item
from inference.common.loop import Prediction, run_loop
from inference.common.paths import FRAME_SIZE
from inference.common.writer import RunWriter, decoding_config, validate_run
from inference.medreasoner import UPSTREAM_COMMIT, UPSTREAM_REPO
from inference.medreasoner.medsam2 import (
    DEFAULT_SAM2_CONFIG, MEDSAM2_FILE, MEDSAM2_HF_ID, MEDSAM2_REVISION, MEDSAM2_SHA256, MedSam2Predictor,
    StubPredictor, checkpoint_sha256, sam_input,
)

log = logging.getLogger("inference.medsam2_oracle")

PROMPTS = {"box": "medsam2-oracle-box", "box+points": "medsam2-oracle-boxpoints", "points": "medsam2-oracle-points"}
BOX_SOURCES = ("gt_box_from_mask", "gt_box")
DEFAULT_BOX_SOURCE = "gt_box_from_mask"  # benchmark/README.md section 2: the box for this baseline


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m inference.medsam2_oracle.run", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_k=0)
    g = ap.add_argument_group("oracle prompt")
    g.add_argument("--prompt", choices=sorted(PROMPTS), default="box", help="which ground-truth prompt MedSAM2 gets")
    g.add_argument("--box-source", choices=BOX_SOURCES, default=DEFAULT_BOX_SOURCE,
                   help="gt_box_from_mask = tight box of the GT mask (default); gt_box = corrected target box")
    s = ap.add_argument_group("segmenter (frozen MedSAM2)")
    s.add_argument("--sam2-root", default=os.environ.get("RG_SAM2_ROOT"),
                   help="dir containing the sam2 package: <MedReasoner checkout>/sam_zoo (env RG_SAM2_ROOT)")
    s.add_argument("--sam2-config", default=DEFAULT_SAM2_CONFIG, help="config name inside <sam2-root>/sam2")
    s.add_argument("--sam2-checkpoint", default=os.environ.get("RG_MEDSAM2_CKPT"),
                   help="path to MedSAM2_latest.pt (env RG_MEDSAM2_CKPT)")
    s.add_argument("--sam-device", default="cuda")
    return ap


def oracle_prompt(item: Item, prompt: str, box_source: str) -> Dict[str, Any]:
    """``{"box": [x1,y1,x2,y2] or None, "points": [[x,y],[x,y]] or None}`` in the 840 frame."""
    box = points = None
    if "box" in prompt:
        box = item.get(box_source)
        if box is None or len(box) != 4:
            raise ValueError(f"{item['item_id']}: no {box_source} in items.jsonl")
        box = [float(v) for v in box]
    if "points" in prompt:
        points = item.get("gt_points")
        if not points:
            raise ValueError(f"{item['item_id']}: no gt_points in items.jsonl")
        points = [[float(x), float(y)] for x, y in points]
    return {"box": box, "points": points}


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    if args.k_samples != 0 or args.no_greedy:
        raise SystemExit("MedSAM2 is deterministic: use the default --k-samples 0 (sample_idx 0 only)")
    model_name = PROMPTS[args.prompt]
    items = select_from_args(args)
    cache = image_cache_from_args(args)
    run_id = resolve_run_id(args)
    extra: Dict[str, Any] = {"x_upstream": f"{UPSTREAM_REPO}@{UPSTREAM_COMMIT} (eval/statistic.py)"}

    stub: Optional[DryRunModel] = None
    if args.dry_run:
        stub = DryRunModel(seed=0, fail_prob=args.dry_run_fail_prob)
        predictor: Any = StubPredictor(stub)
    else:
        if not args.sam2_root or not args.sam2_checkpoint:
            raise SystemExit("--sam2-root and --sam2-checkpoint are required (see README)")
        predictor = MedSam2Predictor(args.sam2_root, args.sam2_config, args.sam2_checkpoint, device=args.sam_device)
        sha = checkpoint_sha256(args.sam2_checkpoint)
        if sha != MEDSAM2_SHA256:
            log.warning("MedSAM2 checkpoint sha256 %s differs from %s@%s/%s", sha, MEDSAM2_HF_ID, MEDSAM2_REVISION,
                        MEDSAM2_FILE)
        extra.update(x_sam2_root=str(args.sam2_root), x_sam2_checkpoint=str(args.sam2_checkpoint),
                     x_sam2_checkpoint_sha256=sha)
    extra["x_segmenter_image_size"] = predictor.image_size

    def infer(item: Item, sample_indices: List[int]) -> Dict[int, Prediction]:
        if stub is not None:
            stub.maybe_fail(item, 0)
        image = cache.load(item)
        if image.size != (FRAME_SIZE, FRAME_SIZE):
            raise ValueError(f"expected an {FRAME_SIZE}x{FRAME_SIZE} image, got {image.size}")
        prompt = oracle_prompt(item, args.prompt, args.box_source)
        predictor.set_image(sam_input(image))  # statistic.py L196
        if isinstance(predictor, StubPredictor):
            predictor.set_context(item, 0)
        pts = None if prompt["points"] is None else np.array(prompt["points"])
        labels = None if pts is None else np.array([1] * len(pts))
        box = None if prompt["box"] is None else np.array(prompt["box"])
        ms = predictor.predict(point_coords=pts, point_labels=labels, box=box)
        mask, iou = ms.best()
        signals = {
            "seg_pred_iou": iou,
            "seg_multimask_ious": [float(v) for v in ms.scores],
            "x_seg_object_score_logit": ms.object_score_logit,
            "x_box_source": args.box_source if prompt["box"] is not None else None,
        }
        return {0: Prediction(mask=mask, pred_box=prompt["box"], pred_points=prompt["points"], signals=signals)}

    weights = {
        "segmenter": f"{MEDSAM2_HF_ID}@{MEDSAM2_REVISION}/{MEDSAM2_FILE}",
        "segmenter_code": f"{UPSTREAM_REPO}@{UPSTREAM_COMMIT}/sam_zoo/sam2",
        "segmenter_config": args.sam2_config,
    }
    decoding = decoding_config(
        temperature=None, top_p=None, top_k=None, max_new_tokens=None, K=0,
        prompt=args.prompt, box_source=args.box_source if "box" in args.prompt else None,
        multimask_output=True, selection="argmax predicted IoU",
    )
    with RunWriter.for_run(
        args.runs_dir, model_name, run_id, weights=weights, decoding=decoding, logprob_top_k=None,
        notes=f"MedSAM2 oracle ({args.prompt} from {args.box_source if 'box' in args.prompt else 'gt_points'})",
        extra_meta=extra, shard=args.shard, dry_run=args.dry_run, resume=not args.no_resume,
        retry_errors=not args.no_retry_errors,
        code_files=[__file__, str(Path(__file__).resolve().parents[1] / "medreasoner" / "medsam2.py")],
        env_packages=("hydra-core", "omegaconf", "iopath"),
    ) as writer:
        work = writer.pending(items, sample_indices_from_args(args))
        stats = run_loop(writer, work, infer, max_consecutive_errors=args.max_consecutive_errors)
    problems = validate_run(writer.run_dir)
    print(json.dumps({
        "run_dir": str(writer.run_dir), "items_selected": len(items), "items_run": stats.items,
        "records_written": stats.records, "errors": stats.errors, "n_items": writer.meta["n_items"],
        "elapsed_s": round(stats.elapsed_s, 2), "problems": problems[:20],
    }, indent=2), file=sys.stdout)
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
