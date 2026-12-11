"""BiomedParse v1 inference exactly as upstream's example, plus a dry-run stub.

Upstream (microsoft/BiomedParse @ db5c10782dab2377db4f68bbc03f71c54572e51b):

* ``example_prediction.py`` L13-L22 (== README "Model Setup"): options from
  ``configs/biomedparse_inference.yaml``; ``init_distributed``;
  ``BaseModel(opt, build_model(opt)).from_pretrained(ckpt).eval().cuda()``;
  then ``lang_encoder.get_text_embeddings(BIOMED_CLASSES + ["background"],
  is_eval=True)`` once.
* ``example_prediction.py`` L28, L39, L44, L46: ``image.convert('RGB')``;
  ``interactive_infer_image(model, image, prompts)``; Dice at ``pred > 0.5``;
  ``check_mask_stats(np.array(image), pred*255, modality_type, prompt)``.
* ``inference_utils/inference.py`` L37-L78 ``interactive_infer_image``: resize
  to 1024x1024 bicubic, grounding task, mask logits interpolated back to the
  original H x W, sigmoid -> probability map (one per prompt).
* ``inference_utils/output_processing.py`` L8-L29 ``check_mask_stats``:
  four one-sample K-S tests of the masked-region statistics (``mask_stats``
  L33-L39) against beta fits from ``target_dist.json``; adjusted p-value =
  product ** 0.25. ``get_target_dist`` (L91-L94) re-downloads
  ``target_dist.json`` from the HF ``main`` branch on *every* call, into
  CWD-relative paths; this wrapper loads the pinned file once and installs it
  as ``get_target_dist`` so the same function computes the same value without
  network calls.

``from_pretrained`` (``modeling/BaseModel.py`` L30-L45) and the config loader
use CWD-relative paths, so :class:`BiomedParseV1` changes into the BiomedParse
checkout like upstream's scripts expect (callers must pass absolute paths).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .vocab import BP_V1_SHA256, GITHUB_TARGET_DIST_TARGETS, TARGET_DIST_HF_BLOB_SHA1

log = logging.getLogger(__name__)

#: example_prediction.py L44 / inference.py L76: probability threshold of the binary mask.
MASK_THRESHOLD = 0.5


def git_blob_sha1(path: str) -> str:
    """git blob id of a file (what the HF API reports as ``blobId`` for non-LFS files)."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


class BiomedParseV1:
    """BiomedParse v1 on CUDA. Heavy imports and the ``chdir`` happen here.

    Args:
        root: BiomedParse checkout at the pinned commit (absolute or relative to the start CWD).
        checkpoint: local ``biomedparse_v1.pt`` (pinned HF revision).
        target_dist: local ``target_dist.json`` from the same HF revision.
        verify_checkpoint: hash the 1.8 GB checkpoint and warn on a mismatch.
    """

    def __init__(self, root: str, checkpoint: str, target_dist: str, *, verify_checkpoint: bool = True) -> None:
        root_p = Path(root).expanduser().resolve()
        ckpt = Path(checkpoint).expanduser().resolve()
        tdist = Path(target_dist).expanduser().resolve()
        for p, what in ((root_p / "example_prediction.py", "BiomedParse checkout"), (ckpt, "checkpoint"),
                        (tdist, "target_dist.json")):
            if not p.exists():
                raise FileNotFoundError(f"{what} not found: {p}")
        self.checkpoint_sha256 = file_sha256(str(ckpt)) if verify_checkpoint else None
        if self.checkpoint_sha256 is not None and self.checkpoint_sha256 != BP_V1_SHA256:
            log.warning("biomedparse_v1.pt sha256 %s differs from the pinned %s", self.checkpoint_sha256, BP_V1_SHA256)
        self.target_dist_blob = git_blob_sha1(str(tdist))
        if self.target_dist_blob != TARGET_DIST_HF_BLOB_SHA1:
            log.warning("target_dist.json blob %s differs from HF @ pinned revision (%s)", self.target_dist_blob,
                        TARGET_DIST_HF_BLOB_SHA1)
        with open(tdist, "r", encoding="utf-8") as fh:
            self.target_dist: Dict[str, Any] = json.load(fh)

        os.chdir(str(root_p))  # upstream code reads configs/ and inference_utils/ relative to CWD
        if str(root_p) not in sys.path:
            sys.path.insert(0, str(root_p))
        import torch
        from inference_utils import output_processing  # type: ignore[import-not-found]
        from inference_utils.inference import interactive_infer_image  # type: ignore[import-not-found]
        from modeling import build_model  # type: ignore[import-not-found]
        from modeling.BaseModel import BaseModel  # type: ignore[import-not-found]
        from utilities.arguments import load_opt_from_config_files  # type: ignore[import-not-found]
        from utilities.constants import BIOMED_CLASSES  # type: ignore[import-not-found]
        from utilities.distributed import init_distributed  # type: ignore[import-not-found]

        opt = load_opt_from_config_files(["configs/biomedparse_inference.yaml"])  # example_prediction.py L13
        opt = init_distributed(opt)  # L14
        self.model = BaseModel(opt, build_model(opt)).from_pretrained(str(ckpt)).eval().cuda()  # L20
        with torch.no_grad():  # L21-L22
            self.model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(
                BIOMED_CLASSES + ["background"], is_eval=True)
        dist = self.target_dist
        output_processing.get_target_dist = lambda: dist  # pinned file, no per-call download (L91-L94)
        self._infer = interactive_infer_image
        self._check = output_processing.check_mask_stats

    @property
    def targets(self) -> Mapping[str, Sequence[str]]:
        return {k: list(v.keys()) for k, v in self.target_dist.items()}

    def predict(self, image_rgb: Any, prompt: str) -> np.ndarray:
        """Probability map (H, W) float for one text prompt (``interactive_infer_image``)."""
        prob = self._infer(self.model, image_rgb, [prompt])
        return np.asarray(prob[0], dtype=np.float32)

    def pvalue(self, image_rgb: Any, prob: np.ndarray, key: str, target: str) -> float:
        """``check_mask_stats(np.array(image), pred*255, key, target)`` (example_prediction.py L46)."""
        return float(self._check(np.array(image_rgb), prob * 255, key, target))


class StubBiomedParse:
    """Dry-run stand-in: deterministic probability maps from ``DryRunModel`` (no torch, no network)."""

    def __init__(self, stub: Any) -> None:
        self.stub = stub
        self.checkpoint_sha256 = None
        self.target_dist_blob = None
        self._item: Optional[Dict[str, Any]] = None

    @property
    def targets(self) -> Mapping[str, Sequence[str]]:
        return GITHUB_TARGET_DIST_TARGETS

    def set_context(self, item: Dict[str, Any]) -> None:
        self._item = item

    def predict(self, image_rgb: Any, prompt: str) -> np.ndarray:
        if self._item is None:
            raise RuntimeError("StubBiomedParse.set_context was not called")
        w, h = image_rgb.size
        seg = self.stub.segment(self._item, 0)
        rng = self.stub.rng(self._item["item_id"], 0, "biomedparse")
        small = seg.masks[0].astype(np.float32) * 0.45 + rng.uniform(0.0, 0.5, size=seg.masks[0].shape).astype(np.float32)
        from PIL import Image

        bilinear = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
        prob = np.asarray(Image.fromarray(small).resize((w, h), bilinear), dtype=np.float32)
        return np.clip(prob, 0.0, 1.0)

    def pvalue(self, image_rgb: Any, prob: np.ndarray, key: str, target: str) -> float:
        assert self._item is not None
        return float(self.stub.rng(self._item["item_id"], 0, f"pvalue|{key}|{target}").uniform(0.0, 1.0))
