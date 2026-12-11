"""Frozen MedSAM2 exactly as MedReasoner's ``eval/statistic.py`` runs it, plus a dry-run stub.

Upstream (PRIS-CV/MedReasoner @ 920fc2cf09f3620fcd33bdc62ba5db7d538b5662):

* ``eval/statistic.py`` L44-L54: ``sys.path`` gets ``sam_zoo`` (L22), the
  global Hydra instance is cleared and re-initialised on the ``sam_zoo/sam2``
  directory, and ``SAM2ImagePredictor(build_sam2("sam2_hiera_t512.yaml",
  ckpt))`` is built with ``build_sam2``'s defaults (device ``cuda``,
  ``apply_postprocessing=True``; ``sam_zoo/sam2/build_sam.py`` L71-L97).
  ``sam_zoo/sam2/sam2_hiera_t512.yaml`` is a symlink to
  ``configs/sam2.1/sam2.1_hiera_t512.yaml``, which sets ``image_size: 1024``
  (L88). The official MedSAM2 repo's config of the same name uses 512
  (bowang-lab/MedSAM2 @ 332f30d ``sam2/configs/sam2.1_hiera_t512.yaml`` L88),
  and its predictor derives the feature sizes from it. MedReasoner's numbers
  come from the 1024 setting, so that is the default here (``--sam2-root``
  points at MedReasoner's ``sam_zoo``).
* ``eval/statistic.py`` L196: ``set_image(np.array(image))`` on the parquet
  image (RGB, HxWx3 uint8).
* ``eval/statistic.py`` L202-L227: three ``predict`` calls with the default
  ``multimask_output=True`` (``sam2_image_predictor.py`` L237-L246): points only
  (labels all 1), box only, points + box; each keeps
  ``masks[np.argsort(scores)[::-1][0]]``. :func:`segment_three_ways` makes the
  same three calls in the same order.

``predict`` returns masks as float 0/1 at the image resolution (``masks >
mask_threshold`` = logits > 0, then ``.float()``; L300, L435-L436), so
``> 0.5`` recovers the binary mask exactly. Its third output is the decoder's
low-resolution logits, ``(C, image_size // 4, image_size // 4)`` float32
(256x256 at the 1024 config), clamped to [-32, 32] (L431-L434, L302); the
full-resolution masks come from bilinearly upsampling the *unclamped* logits
(``utils/transforms.py`` ``postprocess_masks``, no hole filling at the
predictor's defaults). :attr:`MaskSet.low_res_logits` keeps it, so the kept
mask's logits can be saved for S_sdc (``sidecars.py``). The decoder's object-score logit
(``pred_obj_scores: true``) is computed but not returned by ``predict``; a
read-only forward hook on ``model.sam_mask_decoder`` records it
(``modeling/sam/mask_decoder.py`` L136-L166 returns it as the 4th output)
without changing the masks.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

#: Config name used by eval/statistic.py L51 (resolved inside ``<sam2-root>/sam2``).
DEFAULT_SAM2_CONFIG = "sam2_hiera_t512.yaml"
#: wanglab/MedSAM2 revision and file used by MedReasoner (scripts/eval_grounding.sh L79).
MEDSAM2_HF_ID = "wanglab/MedSAM2"
MEDSAM2_REVISION = "e4a6f35edd7e091619cbc0750f462f1574e23955"
MEDSAM2_FILE = "MedSAM2_latest.pt"
#: sha256 of that file (HF LFS metadata of wanglab/MedSAM2 @ e4a6f35).
MEDSAM2_SHA256 = "c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060"


@dataclass
class MaskSet:
    """One ``predict`` call: ``masks`` (C, H, W) bool, ``scores`` (C,) predicted IoUs.

    ``low_res_logits`` is ``predict``'s third output, (C, h, w) float32 (``None``
    when the predictor does not provide it); ``low_res_logits[best_index()]``
    belongs to the kept mask.
    """

    masks: np.ndarray
    scores: np.ndarray
    object_score_logit: Optional[float] = None
    low_res_logits: Optional[np.ndarray] = None

    def best_index(self) -> int:
        """``np.argsort(scores)[::-1][0]`` exactly as statistic.py L208/L217/L226."""
        return int(np.argsort(self.scores)[::-1][0])

    def best(self) -> Tuple[np.ndarray, float]:
        i = self.best_index()
        return self.masks[i], float(self.scores[i])


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice of two binary masks; two empty masks agree perfectly (1.0)."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"mask shapes differ: {a.shape} vs {b.shape}")
    sa, sb = int(a.sum()), int(b.sum())
    if sa + sb == 0:
        return 1.0
    return 2.0 * int(np.logical_and(a, b).sum()) / (sa + sb)


@dataclass
class ThreeWay:
    """Masks for the three prompt modes of statistic.py L202-L227."""

    points: MaskSet
    box: MaskSet
    joint: MaskSet

    def pairwise_dice(self) -> Dict[str, float]:
        p, b, j = self.points.best()[0], self.box.best()[0], self.joint.best()[0]
        return {"points_box": dice(p, b), "points_joint": dice(p, j), "box_joint": dice(b, j)}

    def agreement(self) -> float:
        """Mean pairwise Dice of the three kept masks (schema ``seg_prompt_agreement``)."""
        d = self.pairwise_dice()
        return float(np.mean(list(d.values())))


def segment_three_ways(predictor: Any, box: Sequence[float], points: Sequence[Sequence[float]]) -> ThreeWay:
    """statistic.py L202-L227: points only, box only, points + box (same order, same arguments)."""
    pts = np.array(points)
    labels = np.array([1] * len(points))
    m_p = predictor.predict(point_coords=pts, point_labels=labels, box=None)
    m_b = predictor.predict(point_coords=None, point_labels=None, box=np.array(box))
    m_j = predictor.predict(point_coords=pts, point_labels=labels, box=np.array(box))
    return ThreeWay(points=m_p, box=m_b, joint=m_j)


def sam_input(image: Any) -> np.ndarray:
    """``np.array(image)`` as statistic.py L196 (RGB HxWx3 uint8).

    All 2,480 U-MRG test PNGs are stored as 8-bit RGB (checked on the
    parquet), so the conversion branch never runs on this benchmark; it only
    keeps the predictor's 3-channel assertion from firing on other inputs.
    """
    arr = np.array(image)
    if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] != 3):
        log.warning("image is not 3-channel RGB (shape %s); converting", arr.shape)
        arr = np.array(image.convert("RGB"))
    return arr


class MedSam2Predictor:
    """``SAM2ImagePredictor`` built as statistic.py L44-L54. Heavy imports happen here.

    Args:
        sam2_root: directory that *contains* the ``sam2`` package, i.e.
            MedReasoner's ``sam_zoo`` (default config) or a MedSAM2 checkout.
        config_name: config inside ``<sam2_root>/sam2`` (default ``sam2_hiera_t512.yaml``).
        checkpoint: path to ``MedSAM2_latest.pt``.
        device: torch device (statistic.py uses build_sam2's default ``cuda``).
    """

    def __init__(self, sam2_root: str, config_name: str, checkpoint: str, device: str = "cuda") -> None:
        root = Path(sam2_root).expanduser().resolve()
        if not (root / "sam2" / "__init__.py").exists():
            raise FileNotFoundError(f"{root} does not contain the sam2 package (expected MedReasoner's sam_zoo/)")
        ckpt = Path(checkpoint).expanduser().resolve()
        if not ckpt.exists():
            raise FileNotFoundError(f"MedSAM2 checkpoint not found: {ckpt}")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))  # statistic.py L22
        import torch  # noqa: F401  (lazy)
        from hydra import initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        from sam2.build_sam import build_sam2  # type: ignore[import-not-found]
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore[import-not-found]

        GlobalHydra.instance().clear()  # statistic.py L49
        # statistic.py L50-L52 uses initialize(config_path='../sam_zoo/sam2'), i.e. this directory.
        initialize_config_dir(config_dir=str(root / "sam2"))
        self.predictor = SAM2ImagePredictor(build_sam2(config_name, str(ckpt), device=device))
        self.image_size = int(getattr(self.predictor.model, "image_size", -1))
        self._last_obj: List[float] = []

        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            try:
                self._last_obj.append(float(output[3].reshape(-1)[0].float().cpu()))
            except Exception:  # pragma: no cover - never let the hook break prediction
                self._last_obj.append(float("nan"))

        self.predictor.model.sam_mask_decoder.register_forward_hook(_hook)
        log.info("MedSAM2 loaded from %s (config %s, image_size %s)", ckpt, config_name, self.image_size)

    def set_image(self, image_rgb: np.ndarray) -> None:
        self.predictor.set_image(image_rgb)

    def predict(self, point_coords: Any = None, point_labels: Any = None, box: Any = None) -> MaskSet:
        self._last_obj.clear()
        masks, scores, low_res = self.predictor.predict(point_coords=point_coords, point_labels=point_labels, box=box)
        obj = self._last_obj[-1] if self._last_obj else None
        return MaskSet(np.asarray(masks) > 0.5, np.asarray(scores, dtype=np.float64), obj,
                       np.asarray(low_res, dtype=np.float32))


def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1) x (2r+1) window of the last two axes, edge-padded (separable cumulative sums)."""
    out = np.asarray(a, dtype=np.float64)
    for axis in (-1, -2):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
        n = out.shape[axis]
        hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
        lo = np.take(c, np.arange(0, n), axis=axis)
        out = (hi - lo) / (2 * r + 1)
    return out


def stub_low_res_logits(rng: np.random.Generator, masks: np.ndarray, scale: float = 12.0, radius: int = 3,
                        noise: float = 0.4) -> np.ndarray:
    """Synthetic SAM2-like low-res logits (C, h, w) float32 whose sign follows ``masks`` (C, h, w) bool.

    A box-blurred +-1 map scaled to about +-12 (soft over a few low-res
    pixels at the boundary, saturated inside and outside), plus small noise,
    clamped to [-32, 32] as ``SAM2ImagePredictor._predict`` does.
    """
    m = np.asarray(masks, dtype=bool)
    field = scale * _box_blur(np.where(m, 1.0, -1.0), radius) + rng.normal(0.0, noise, size=m.shape)
    return np.clip(field, -32.0, 32.0).astype(np.float32)


class StubPredictor:
    """Dry-run stand-in for :class:`MedSam2Predictor` built on ``inference.common.DryRunModel``.

    Mirrors SAM2's output path: synthetic low-res logits at ``image_size // 4``
    (:func:`stub_low_res_logits`), full-resolution masks = bilinear upsampling
    to the image size (``inference.common.masks.upsample_logits``, the numpy
    twin of ``postprocess_masks``) ``> 0``. Call :meth:`set_context` before
    each sample so the synthetic outputs are deterministic per (item, sample).
    """

    def __init__(self, stub: Any) -> None:
        self.stub = stub
        self._item: Optional[Dict[str, Any]] = None
        self._sample = 0
        self.image_size = 1024
        self._hw = (840, 840)

    def set_context(self, item: Dict[str, Any], sample_idx: int) -> None:
        self._item, self._sample = item, int(sample_idx)

    def set_image(self, image_rgb: np.ndarray) -> None:
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB, got {image_rgb.shape}")
        self._hw = (int(image_rgb.shape[0]), int(image_rgb.shape[1]))

    def predict(self, point_coords: Any = None, point_labels: Any = None, box: Any = None) -> MaskSet:
        from inference.common.masks import upsample_logits

        if self._item is None:
            raise RuntimeError("StubPredictor.set_context was not called")
        if box is None:
            pts = np.asarray(point_coords, dtype=float).reshape(-1, 2)
            box = [pts[:, 0].min() - 40, pts[:, 1].min() - 40, pts[:, 0].max() + 40, pts[:, 1].max() + 40]
        b = [float(v) for v in np.asarray(box, dtype=float).reshape(-1)]
        b = [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])]
        seg = self.stub.segment(self._item, self._sample, box=b)
        if seg.masks.shape[1:] != (self.image_size // 4, self.image_size // 4):
            raise ValueError(f"stub masks {seg.masks.shape} are not at the low-res size {self.image_size // 4}")
        rng = self.stub.rng(self._item["item_id"], self._sample, f"low-res-logits|{b}")
        low_res = stub_low_res_logits(rng, seg.masks)
        masks = upsample_logits(low_res, self._hw) > 0
        obj = float(np.log(max(seg.iou_predictions.max(), 1e-3) / max(1 - seg.iou_predictions.max(), 1e-3)))
        return MaskSet(masks, seg.iou_predictions.astype(np.float64), obj, low_res)


def checkpoint_sha256(path: str, chunk: int = 1 << 20) -> str:
    """SHA-256 of a checkpoint file (recorded in meta.json)."""
    import hashlib

    h = hashlib.sha256()
    with open(os.fspath(path), "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()
