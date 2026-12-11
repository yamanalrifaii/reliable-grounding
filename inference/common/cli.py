"""Command-line options shared by every adapter's ``run.py``.

Typical use::

    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--model-path", ...)          # adapter-specific options
    args = ap.parse_args()
    setup_logging(args.log_level)
    items = select_from_args(args)
    cache = image_cache_from_args(args)
    with RunWriter.for_run(args.runs_dir, MODEL, resolve_run_id(args), ..., shard=args.shard,
                           dry_run=args.dry_run, resume=not args.no_resume,
                           retry_errors=not args.no_retry_errors) as writer:
        work = writer.pending(items, sample_indices_from_args(args))
        run_loop(writer, work, infer, max_consecutive_errors=args.max_consecutive_errors)
"""

from __future__ import annotations

import argparse
import logging
from typing import List

from .images import ImageCache
from .items import Item, load_items


def add_common_args(parser: argparse.ArgumentParser, *, default_k: int = 0) -> None:
    """Add the data-selection, run and dry-run options (see ``--help``)."""
    data = parser.add_argument_group("item selection (applied in this order)")
    data.add_argument("--items", default=None, help="items.jsonl (default: $RG_ITEMS_PATH or benchmark/items.jsonl)")
    data.add_argument(
        "--subset", default=None,
        help="comma-separated AND of flags, '!flag' negations, 'all', or '@ids.txt' "
             "(e.g. clean_shared_strict or '!umrg_train_same_volume,mis_scaled')",
    )
    data.add_argument("--modality", default=None, help="comma-separated modality values, e.g. 'CT,X-ray'")
    data.add_argument("--group6", default=None, help="comma-separated calibration cells, e.g. 'CT,XR+MG'")
    data.add_argument("--sample", type=int, default=None, help="deterministic random subset of this size")
    data.add_argument("--seed", type=int, default=0, help="seed for --sample")
    data.add_argument("--limit", type=int, default=None, help="keep the first N selected items")
    data.add_argument("--shard", default=None, help="'i/N': process every N-th item starting at i (0-based)")

    imgs = parser.add_argument_group("images")
    imgs.add_argument("--image-cache", default=None, help="PNG cache dir (default: $RG_IMAGE_CACHE)")
    imgs.add_argument("--parquet-dir", default=None, help="U-MRG parquet dir (default: $UMRG_PARQUET_DIR)")
    imgs.add_argument("--no-extract", action="store_true", help="never read the parquet; the cache must be complete")

    run = parser.add_argument_group("run")
    run.add_argument("--runs-dir", default=None, help="root of runs/<model>/<run_id> (default: $RG_RUNS_DIR or ./runs)")
    run.add_argument("--run-id", default=None, help="run directory name (required unless --dry-run, which defaults to 'dryrun')")
    run.add_argument("--k-samples", type=int, default=default_k, help="number of sampled chains K (sample_idx 1..K)")
    run.add_argument("--no-greedy", action="store_true", help="skip sample_idx 0 (the greedy/deterministic output)")
    run.add_argument("--no-resume", action="store_true", help="fail if the run directory already has records")
    run.add_argument("--no-retry-errors", action="store_true", help="on resume, do not redo samples that errored")
    run.add_argument("--max-consecutive-errors", type=int, default=20, help="abort after this many failing items in a row (0 = never)")
    run.add_argument("--log-level", default="INFO", help="logging level")

    dry = parser.add_argument_group("dry run (no model is loaded)")
    dry.add_argument("--dry-run", action="store_true", help="run the full I/O pipeline with a synthetic model stub")
    dry.add_argument("--dry-run-fail-prob", type=float, default=0.0, help="probability that the stub raises (tests error capture)")


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def select_from_args(args: argparse.Namespace) -> List[Item]:
    """Load ``--items`` and apply ``--subset/--modality/--group6/--sample/--limit/--shard``."""
    return load_items(
        args.items, subset=args.subset, modality=args.modality, group6=args.group6,
        sample=args.sample, seed=args.seed, limit=args.limit, shard=args.shard,
    )


def image_cache_from_args(args: argparse.Namespace) -> ImageCache:
    return ImageCache(args.image_cache, args.parquet_dir, extract=not args.no_extract)


def sample_indices(k: int, include_greedy: bool = True) -> List[int]:
    """``[0, 1, ..., K]`` (or ``[1, ..., K]`` without the greedy output)."""
    if k < 0:
        raise ValueError("K must be >= 0")
    idx = list(range(1, k + 1))
    return [0] + idx if include_greedy else idx


def sample_indices_from_args(args: argparse.Namespace) -> List[int]:
    idx = sample_indices(args.k_samples, include_greedy=not args.no_greedy)
    if not idx:
        raise SystemExit("nothing to do: --no-greedy with --k-samples 0")
    return idx


def resolve_run_id(args: argparse.Namespace, dry_run_default: str = "dryrun") -> str:
    """``--run-id``; required for real runs so a restart resumes the same directory."""
    if args.run_id:
        return str(args.run_id)
    if getattr(args, "dry_run", False):
        return dry_run_default
    raise SystemExit("--run-id is required (reuse the same id to resume an interrupted run)")
