"""Shared, dependency-light utilities for the inference adapters.

Runtime dependencies: numpy and Pillow; pyarrow only when images must be
extracted from the U-MRG parquet (pre-fill the cache to avoid it). Nothing
here imports torch, transformers or vLLM, so it works in every model
environment and on a machine without CUDA.

Modules:

* :mod:`.items`   - load/filter ``benchmark/items.jsonl`` (subset, modality,
  group6, sample, limit, shard).
* :mod:`.images`  - parquet -> on-disk PNG cache (verbatim bytes, id-checked).
* :mod:`.writer`  - ``runs/<model>/<run_id>/`` writer (meta.json, append-only
  predictions.jsonl, 840x840 masks), resume, compaction, validation.
* :mod:`.masks`   - binary mask conversion, nearest resize, SAM2-style logit upsampling,
  box/point geometry.
* :mod:`.entropy` - token-entropy signals from top-k log-probs.
* :mod:`.loop`    - per-item / batched driver with timing and error capture.
* :mod:`.runtime` - Timer, error formatting, progress, env/GPU provenance.
* :mod:`.dryrun`  - synthetic model stub and a reference dry-run adapter.
* :mod:`.cli`     - shared argparse options.
* :mod:`.naming`  - schema-safe file names.

Names below are re-exported lazily (PEP 562): ``import inference.common``
loads no submodule until an attribute is used, and ``python -m
inference.common.<module>`` entry points run without a double import.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict, List

_EXPORTS: Dict[str, str] = {
    # cli
    "add_common_args": "cli", "image_cache_from_args": "cli", "resolve_run_id": "cli",
    "sample_indices": "cli", "sample_indices_from_args": "cli", "select_from_args": "cli",
    "setup_logging": "cli",
    # dryrun
    "DryRunError": "dryrun", "DryRunModel": "dryrun", "StubGeneration": "dryrun", "StubSegmentation": "dryrun",
    # entropy
    "DEFAULT_ESTIMATOR": "entropy", "ESTIMATORS": "entropy", "TokenLogprobs": "entropy",
    "coordinate_token_indices": "entropy", "entropy_from_logits": "entropy", "entropy_from_topk": "entropy",
    "span_token_indices": "entropy",
    # images
    "ImageCache": "images", "ItemMismatchError": "images", "ParquetSource": "images",
    # items
    "FLAG_KEYS": "items", "GROUP6": "items", "MODALITY_TO_GROUP6": "items", "Item": "items",
    "group6_of": "items", "index_items": "items", "load_items": "items", "parse_shard": "items",
    "read_items": "items", "select_items": "items",
    # loop
    "LoopStats": "loop", "Prediction": "loop", "run_batched": "loop", "run_loop": "loop",
    # masks
    "box_from_mask": "masks", "box_out_of_image": "masks", "clip_box": "masks", "encode_mask_png": "masks",
    "read_mask_png": "masks", "resize_nearest": "masks", "scale_box": "masks", "scale_points": "masks",
    "to_bool_mask": "masks", "upsample_logits": "masks",
    # naming
    "SafeNamer": "naming", "cache_filename": "naming", "sanitize": "naming",
    # paths
    "FRAME_SIZE": "paths", "PROJECT_ROOT": "paths",
    # runtime
    "ErrorBudget": "runtime", "Progress": "runtime", "Timer": "runtime", "TooManyErrors": "runtime",
    "collect_env": "runtime", "detect_gpu": "runtime", "format_exception": "runtime",
    # writer
    "DECODING_KEYS": "writer", "META_KEYS": "writer", "SCHEMA_FIELDS": "writer", "SIGNAL_KEYS": "writer",
    "MetaMismatchError": "writer", "RunWriter": "writer", "decoding_config": "writer",
    "dedupe_records": "writer", "load_predictions": "writer", "run_in_progress": "writer", "validate_run": "writer",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_EXPORTS))


if TYPE_CHECKING:  # static analysers see the eager imports
    from .cli import (  # noqa: F401
        add_common_args, image_cache_from_args, resolve_run_id, sample_indices,
        sample_indices_from_args, select_from_args, setup_logging,
    )
    from .dryrun import DryRunError, DryRunModel, StubGeneration, StubSegmentation  # noqa: F401
    from .entropy import (  # noqa: F401
        DEFAULT_ESTIMATOR, ESTIMATORS, TokenLogprobs, coordinate_token_indices, entropy_from_logits,
        entropy_from_topk, span_token_indices,
    )
    from .images import ImageCache, ItemMismatchError, ParquetSource  # noqa: F401
    from .items import (  # noqa: F401
        FLAG_KEYS, GROUP6, MODALITY_TO_GROUP6, Item, group6_of, index_items, load_items, parse_shard,
        read_items, select_items,
    )
    from .loop import LoopStats, Prediction, run_batched, run_loop  # noqa: F401
    from .masks import (  # noqa: F401
        box_from_mask, box_out_of_image, clip_box, encode_mask_png, read_mask_png, resize_nearest,
        scale_box, scale_points, to_bool_mask, upsample_logits,
    )
    from .naming import SafeNamer, cache_filename, sanitize  # noqa: F401
    from .paths import FRAME_SIZE, PROJECT_ROOT  # noqa: F401
    from .runtime import (  # noqa: F401
        ErrorBudget, Progress, Timer, TooManyErrors, collect_env, detect_gpu, format_exception,
    )
    from .writer import (  # noqa: F401
        DECODING_KEYS, META_KEYS, SCHEMA_FIELDS, SIGNAL_KEYS, MetaMismatchError, RunWriter,
        decoding_config, dedupe_records, load_predictions, run_in_progress, validate_run,
    )
