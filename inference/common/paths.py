"""Default file locations for the inference adapters.

Every default can be overridden with an environment variable, so the same
code runs unchanged on the Mac (where the benchmark is built) and on the GPU
machine (where the adapters run):

==================  ==================================================  =========================================
Environment var     Meaning                                             Default
==================  ==================================================  =========================================
``RG_ITEMS_PATH``   ``benchmark/items.jsonl``                           ``<project>/benchmark/items.jsonl``
``UMRG_PARQUET_DIR``  directory holding ``test-0000{0,1}-of-00002.parquet``  the local audit download (see below)
``RG_RUNS_DIR``     root of ``runs/<model>/<run_id>/``                   ``<project>/runs``
``RG_IMAGE_CACHE``  on-disk PNG cache of the released test images        ``<project>/cache/images_released-grey``
==================  ==================================================  =========================================

``UMRG_PARQUET_DIR`` is the same variable ``benchmark/gt.py`` uses.
"""

from __future__ import annotations

import os
from pathlib import Path

#: Root of the ``reliable-grounding`` project (``inference/common/paths.py`` -> 2 levels up).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

#: Side length of every U-MRG-14K test image and mask (all are 840x840).
FRAME_SIZE: int = 840

#: Persistent copy of the U-MRG-14K test parquet shards downloaded during the audit
#: (HF ``zzzyzh/U_MRG_14k`` @ ``c09466bec193fc4600d1cfacde3e15918ba7e2a4``).
DEFAULT_PARQUET_DIR: str = str(PROJECT_ROOT / "data" / "umrg14k" / "parquet")


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser() if value else default


def items_path() -> Path:
    """Path of ``benchmark/items.jsonl`` (env ``RG_ITEMS_PATH``)."""
    return _env_path("RG_ITEMS_PATH", PROJECT_ROOT / "benchmark" / "items.jsonl")


def parquet_dir() -> Path:
    """Directory of the U-MRG-14K test parquet shards (env ``UMRG_PARQUET_DIR``)."""
    return _env_path("UMRG_PARQUET_DIR", Path(DEFAULT_PARQUET_DIR))


def runs_dir() -> Path:
    """Root directory for ``runs/<model>/<run_id>/`` (env ``RG_RUNS_DIR``)."""
    return _env_path("RG_RUNS_DIR", PROJECT_ROOT / "runs")


def image_cache_dir() -> Path:
    """On-disk PNG cache of the released (grey) test images (env ``RG_IMAGE_CACHE``)."""
    return _env_path("RG_IMAGE_CACHE", PROJECT_ROOT / "cache" / "images_released-grey")
