"""BiomedParse v1 prompted with the oracle target name -> cached predictions (deterministic, K = 0).

Each covered item (see :mod:`.vocab`; uncovered items are skipped and
counted) is segmented with the BiomedParse target name for its category
(``--prompt-style target``, as in upstream's examples, or
``target_site_modality``, the ``"{target} in {site} {modality}"`` sentence form
of its training data). Inference mirrors upstream ``example_prediction.py``
(see :mod:`.model`): ``image.convert("RGB")`` -> ``interactive_infer_image`` ->
probability map at 840x840 -> mask ``> 0.5``; ``presence_pvalue`` =
``check_mask_stats(np.array(image), prob*255, key, target)`` when
``target_dist.json`` lists the target for the item's modality-site key,
else null.

Signals: ``presence_pvalue``; ``x_mask_prob_mean`` (mean probability inside
the mask, the first statistic of ``mask_stats``), ``x_mask_prob_max``,
``x_bp_prompt``, ``x_bp_tier`` (exact / synonym), ``x_pvalue_key``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from inference.common.cli import (
    add_common_args, image_cache_from_args, resolve_run_id, sample_indices_from_args, select_from_args,
    setup_logging,
)
from inference.common.dryrun import DryRunModel
from inference.common.items import Item
from inference.common.loop import Prediction, run_loop
from inference.common.paths import FRAME_SIZE, image_cache_dir, items_path, parquet_dir, runs_dir
from inference.common.writer import RunWriter, decoding_config, validate_run

from .model import MASK_THRESHOLD, BiomedParseV1, StubBiomedParse
from .vocab import (
    BP_CODE_COMMIT, BP_HF_REVISION, BP_REPO, BP_V1_FILE, PROMPT_STYLES, TIERS, BPPrompt, pvalue_target, resolve,
)

log = logging.getLogger("inference.biomedparse_oracle")

MODEL_NAME = "biomedparse-oracle-text"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m inference.biomedparse_oracle.run", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_k=0)
    g = ap.add_argument_group("BiomedParse v1")
    g.add_argument("--biomedparse-root", default=os.environ.get("RG_BIOMEDPARSE_ROOT"),
                   help=f"checkout of {BP_REPO} @ {BP_CODE_COMMIT[:8]} (env RG_BIOMEDPARSE_ROOT)")
    g.add_argument("--checkpoint", default=os.environ.get("RG_BIOMEDPARSE_CKPT"),
                   help=f"local {BP_V1_FILE} from HF @ {BP_HF_REVISION[:8]} (env RG_BIOMEDPARSE_CKPT)")
    g.add_argument("--target-dist", default=os.environ.get("RG_BIOMEDPARSE_TARGET_DIST"),
                   help="local target_dist.json from the same HF revision (env RG_BIOMEDPARSE_TARGET_DIST)")
    g.add_argument("--skip-checkpoint-hash", action="store_true", help="do not sha256 the 1.8 GB checkpoint")
    g.add_argument("--prompt-style", choices=PROMPT_STYLES, default="target")
    g.add_argument("--tiers", default="exact,synonym",
                   help="comma-separated mapping tiers to run: exact (name from the item id), synonym")
    return ap


def _absolutize(args: argparse.Namespace) -> None:
    """Resolve every path before BiomedParse changes the working directory."""
    args.items = str(Path(args.items).resolve()) if args.items else str(items_path().resolve())
    args.image_cache = str(Path(args.image_cache).resolve()) if args.image_cache else str(image_cache_dir().resolve())
    args.parquet_dir = str(Path(args.parquet_dir).resolve()) if args.parquet_dir else str(parquet_dir())
    args.runs_dir = str(Path(args.runs_dir).resolve()) if args.runs_dir else str(runs_dir().resolve())
    for name in ("biomedparse_root", "checkpoint", "target_dist"):
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    if args.subset and args.subset.startswith("@"):
        args.subset = "@" + str(Path(args.subset[1:]).resolve())


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    if args.k_samples != 0 or args.no_greedy:
        raise SystemExit("BiomedParse is deterministic: use the default --k-samples 0 (sample_idx 0 only)")
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    unknown = sorted(set(tiers) - set(TIERS))
    if unknown or not tiers:
        raise SystemExit(f"--tiers must be a non-empty subset of {TIERS}, got {args.tiers!r}")
    _absolutize(args)
    selected = select_from_args(args)
    prompts: Dict[str, BPPrompt] = {}
    for it in selected:
        p = resolve(it)
        if p is not None and p.tier in tiers:
            prompts[it["item_id"]] = p
    items = [it for it in selected if it["item_id"] in prompts]
    log.info("%d of %d selected items are covered by BiomedParse targets (tiers %s); the rest are skipped",
             len(items), len(selected), ",".join(tiers))
    cache = image_cache_from_args(args)
    run_id = resolve_run_id(args)

    stub: Optional[DryRunModel] = None
    if args.dry_run:
        stub = DryRunModel(seed=0, fail_prob=args.dry_run_fail_prob)
        model: Any = StubBiomedParse(stub)
    else:
        if not (args.biomedparse_root and args.checkpoint and args.target_dist):
            raise SystemExit("--biomedparse-root, --checkpoint and --target-dist are required (see README)")
        model = BiomedParseV1(args.biomedparse_root, args.checkpoint, args.target_dist,
                              verify_checkpoint=not args.skip_checkpoint_hash)
    targets = model.targets
    pv_keys = {iid: pvalue_target(p, targets) for iid, p in prompts.items()}
    coverage = Counter(p.tier for p in prompts.values())
    extra: Dict[str, Any] = {
        "x_upstream": f"{BP_REPO}@{BP_CODE_COMMIT} (example_prediction.py, inference_utils/)",
        "x_coverage": {"selected": len(selected), "run": len(items), **{f"tier_{k}": v for k, v in coverage.items()}},
        "x_pvalue_coverage": sum(v is not None for v in pv_keys.values()),
        "x_checkpoint_sha256": model.checkpoint_sha256,
        "x_target_dist_blob_sha1": model.target_dist_blob,
        "x_biomedparse_root": args.biomedparse_root,
    }

    def infer(item: Item, sample_indices: List[int]) -> Dict[int, Prediction]:
        if stub is not None:
            stub.maybe_fail(item, 0)
            model.set_context(item)
        image = cache.load(item)
        if image.size != (FRAME_SIZE, FRAME_SIZE):
            raise ValueError(f"expected an {FRAME_SIZE}x{FRAME_SIZE} image, got {image.size}")
        rgb = image.convert("RGB")  # example_prediction.py L28
        p = prompts[item["item_id"]]
        text = p.text(args.prompt_style)
        prob = model.predict(rgb, text)
        if prob.shape != (FRAME_SIZE, FRAME_SIZE):
            raise ValueError(f"probability map has shape {prob.shape}")
        mask = prob > MASK_THRESHOLD
        kt = pv_keys[item["item_id"]]
        pval = model.pvalue(rgb, prob, kt[0], kt[1]) if kt is not None else None
        signals = {
            "presence_pvalue": pval,
            "x_mask_prob_mean": float(prob[mask].mean()) if mask.any() else None,
            "x_mask_prob_max": float(prob.max()),
            "x_bp_prompt": text,
            "x_bp_tier": p.tier,
            "x_pvalue_key": None if kt is None else f"{kt[0]}/{kt[1]}",
        }
        return {0: Prediction(mask=mask, text="", signals=signals)}

    weights = {
        "model": f"{BP_REPO}@{BP_HF_REVISION}/{BP_V1_FILE}",
        "target_dist": f"{BP_REPO}@{BP_HF_REVISION}/target_dist.json",
        "code": f"{BP_REPO}@{BP_CODE_COMMIT}",
    }
    decoding = decoding_config(
        temperature=None, top_p=None, top_k=None, max_new_tokens=None, K=0,
        prompt_style=args.prompt_style, tiers=",".join(sorted(tiers)), mask_threshold=MASK_THRESHOLD,
    )
    here = Path(__file__).resolve().parent
    with RunWriter.for_run(
        args.runs_dir, MODEL_NAME, run_id, weights=weights, decoding=decoding, logprob_top_k=None,
        notes="BiomedParse v1 with the oracle target name (covered items only; see coverage.md)",
        extra_meta=extra, shard=args.shard, dry_run=args.dry_run, resume=not args.no_resume,
        retry_errors=not args.no_retry_errors,
        code_files=[here / "run.py", here / "model.py", here / "vocab.py"],
        env_packages=("detectron2", "scipy", "timm", "open-clip-torch"),
    ) as writer:
        work = writer.pending(items, sample_indices_from_args(args))
        stats = run_loop(writer, work, infer, max_consecutive_errors=args.max_consecutive_errors)
    problems = validate_run(writer.run_dir)
    print(json.dumps({
        "run_dir": str(writer.run_dir), "items_selected": len(selected), "items_covered": len(items),
        "items_run": stats.items, "records_written": stats.records, "errors": stats.errors,
        "n_items": writer.meta["n_items"], "with_pvalue_target": extra["x_pvalue_coverage"],
        "elapsed_s": round(stats.elapsed_s, 2), "problems": problems[:20],
    }, indent=2), file=sys.stdout)
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
