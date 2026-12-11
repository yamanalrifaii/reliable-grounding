"""Mask encoding and box/point geometry in the 840x840 U-MRG frame.

Schema (``schema/predictions.md``): masks are single-channel 8-bit PNG,
840x840, values 0 or 255; adapters resize model output back to 840x840 with
nearest-neighbour before writing.

Binarisation is the adapter's job, because the threshold is part of each
model's upstream decoding (e.g. ``logits > 0`` for SAM-family decoders,
``sigmoid > 0.5`` elsewhere). :func:`to_bool_mask` therefore refuses float
arrays instead of guessing a threshold.

Before calling :func:`resize_nearest`, adapters must undo any letterbox
padding/cropping their preprocessing added (e.g. SAM ``ResizeLongestSide`` +
pad), so the mask covers exactly the original image. All U-MRG test images are
square, so a non-square mask almost certainly means padding was not removed;
it is rejected unless ``allow_aspect_change=True``.

:func:`upsample_logits` reproduces SAM2's bilinear upsampling of low-resolution
mask logits (``F.interpolate(..., align_corners=False)``) in numpy, so saved
logits (``x_mask_logits_path``) can be turned into 840x840 maps offline.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from .paths import FRAME_SIZE

try:  # Pillow >= 9.1
    _NEAREST = Image.Resampling.NEAREST  # type: ignore[attr-defined]
except AttributeError:  # pragma: no cover - old Pillow
    _NEAREST = Image.NEAREST  # type: ignore[attr-defined]

WH = Tuple[int, int]
FRAME_WH: WH = (FRAME_SIZE, FRAME_SIZE)


def to_bool_mask(mask: Any) -> np.ndarray:
    """Convert a binary mask to a 2-D ``bool`` array.

    Accepts ``bool`` or integer numpy arrays (non-zero = foreground), objects
    with ``.numpy()`` / ``__array__`` (e.g. CPU torch tensors), and PIL images
    (non-zero = foreground). Leading singleton dimensions such as ``(1, H, W)``
    or ``(1, 1, H, W)`` are squeezed.

    Raises:
        TypeError: float input (binarise first, with the upstream threshold).
        ValueError: not 2-D after squeezing leading singleton dims.
    """
    if isinstance(mask, Image.Image):
        arr = np.asarray(mask.convert("L")) > 0
    else:
        if hasattr(mask, "detach"):
            mask = mask.detach()
        if hasattr(mask, "cpu"):
            mask = mask.cpu()
        if hasattr(mask, "numpy") and not isinstance(mask, np.ndarray):
            mask = mask.numpy()
        arr = np.asarray(mask)
        if arr.dtype == np.bool_:
            pass
        elif np.issubdtype(arr.dtype, np.integer):
            arr = arr != 0
        else:
            raise TypeError(
                f"mask dtype {arr.dtype} is not bool/integer; binarise it with the "
                "model's upstream threshold first (e.g. logits > 0 or probs > 0.5)"
            )
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D (H, W), got shape {arr.shape}")
    return arr.astype(bool, copy=False)


def resize_nearest(mask: Any, size: WH = FRAME_WH, *, allow_aspect_change: bool = False) -> np.ndarray:
    """Nearest-neighbour resize of a binary mask to ``size`` = (width, height).

    Uses PIL ``NEAREST`` on a 0/255 ``L`` image, so the output stays binary.
    Returns the input unchanged (as ``bool``) when it already has that size.
    """
    arr = to_bool_mask(mask)
    w, h = int(size[0]), int(size[1])
    if arr.shape == (h, w):
        return arr
    in_h, in_w = arr.shape
    if not allow_aspect_change and abs(in_w / in_h - w / h) > 0.02:
        raise ValueError(
            f"mask aspect {in_w}x{in_h} differs from target {w}x{h}; remove padding/cropping "
            "first or pass allow_aspect_change=True"
        )
    img = Image.fromarray(arr.astype(np.uint8) * 255).resize((w, h), _NEAREST)
    return np.asarray(img) > 127


def encode_mask_png(mask: Any) -> bytes:
    """Encode a 2-D binary mask as a single-channel 8-bit PNG with values 0/255."""
    arr = to_bool_mask(mask)
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8) * 255).save(buf, format="PNG")
    return buf.getvalue()


def read_mask_png(path: Union[str, Path]) -> np.ndarray:
    """Read a mask PNG written by :func:`encode_mask_png` as ``bool`` (non-zero = foreground)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L")) > 0


# --------------------------------------------------------------------------- logits


def _linear_taps(n_in: int, n_out: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Source indices and weights of PyTorch's 1-D linear resize with ``align_corners=False``.

    ATen ``area_pixel_compute_source_index``: ``src = (n_in / n_out) * (dst +
    0.5) - 0.5``, clamped below at 0; ``i1 = i0 + 1`` except at the last
    input index; weights ``1 - (src - i0)`` and ``src - i0``. Computed in
    float32 like the CPU/CUDA kernels for float32 input.
    """
    scale = np.float32(n_in) / np.float32(n_out)
    src = scale * (np.arange(n_out, dtype=np.float32) + np.float32(0.5)) - np.float32(0.5)
    src = np.maximum(src, np.float32(0.0))
    i0 = np.minimum(np.floor(src).astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w1 = np.clip(src - i0.astype(np.float32), 0.0, 1.0).astype(np.float32)
    return i0, i1, (np.float32(1.0) - w1).astype(np.float32), w1


def upsample_logits(logits: Any, size: Tuple[int, int] = (FRAME_SIZE, FRAME_SIZE)) -> np.ndarray:
    """Bilinear resize of float maps ``(..., h, w)`` to ``size`` = (height, width), float32.

    Same arithmetic as ``torch.nn.functional.interpolate(x, size,
    mode="bilinear", align_corners=False)`` without antialiasing, which is
    what SAM2's ``SAM2Transforms.postprocess_masks`` applies to the
    low-resolution mask logits (MedReasoner ``sam_zoo/sam2/utils/transforms.py``
    @ 920fc2c, last line; hole filling and sprinkle removal are off in
    ``SAM2ImagePredictor``'s defaults). The width pass runs first and the height
    pass second, in float32, so values agree with torch up to float32
    rounding. Use it offline to turn a saved ``x_mask_logits_path`` array into
    840x840 per-pixel logits (``> 0`` is SAM2's hard mask; ``sigmoid`` gives
    the probabilities behind S_sdc, plan §11.1).
    """
    x = np.asarray(logits, dtype=np.float32)
    if x.ndim < 2 or x.shape[-1] < 1 or x.shape[-2] < 1:
        raise ValueError(f"logits must be (..., h, w) with h, w >= 1, got shape {x.shape}")
    out_h, out_w = int(size[0]), int(size[1])
    if out_h < 1 or out_w < 1:
        raise ValueError(f"size must be positive, got {size}")
    c0, c1, a0, a1 = _linear_taps(x.shape[-1], out_w)
    tmp = x[..., c0] * a0 + x[..., c1] * a1
    r0, r1, b0, b1 = _linear_taps(x.shape[-2], out_h)
    out = tmp[..., r0, :] * b0[:, None] + tmp[..., r1, :] * b1[:, None]
    return out.astype(np.float32, copy=False)


# --------------------------------------------------------------------------- geometry


def _finite_numbers(values: Sequence[Any], n: Optional[int], what: str) -> List[float]:
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError):
        raise ValueError(f"{what} must contain numbers, got {values!r}") from None
    if n is not None and len(out) != n:
        raise ValueError(f"{what} must have {n} numbers, got {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what} contains non-finite values: {values!r}")
    return out


def scale_box(box: Sequence[float], from_wh: WH, to_wh: WH = FRAME_WH) -> List[float]:
    """Rescale ``[x1, y1, x2, y2]`` from a ``from_wh`` frame to ``to_wh`` (absolute pixels)."""
    x1, y1, x2, y2 = _finite_numbers(box, 4, "box")
    sx, sy = to_wh[0] / from_wh[0], to_wh[1] / from_wh[1]
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]


def scale_points(points: Sequence[Sequence[float]], from_wh: WH, to_wh: WH = FRAME_WH) -> List[List[float]]:
    """Rescale ``[[x, y], ...]`` from ``from_wh`` to ``to_wh``."""
    sx, sy = to_wh[0] / from_wh[0], to_wh[1] / from_wh[1]
    out = []
    for p in points:
        x, y = _finite_numbers(p, 2, "point")
        out.append([x * sx, y * sy])
    return out


def box_out_of_image(box: Optional[Sequence[float]], wh: WH = FRAME_WH) -> Optional[bool]:
    """``True`` if any coordinate of ``box`` is < 0 or > W (x) / > H (y).

    This is the same out-of-bounds test the U-MRG audit used (coordinate >
    840). ``None`` when there is no box.
    """
    if box is None:
        return None
    x1, y1, x2, y2 = _finite_numbers(box, 4, "box")
    w, h = wh
    return bool(min(x1, y1, x2, y2) < 0 or max(x1, x2) > w or max(y1, y2) > h)


def clip_box(box: Sequence[float], wh: WH = FRAME_WH) -> List[float]:
    """Clip ``[x1, y1, x2, y2]`` to ``[0, W] x [0, H]``."""
    x1, y1, x2, y2 = _finite_numbers(box, 4, "box")
    w, h = wh
    return [min(max(x1, 0.0), w), min(max(y1, 0.0), h), min(max(x2, 0.0), w), min(max(y2, 0.0), h)]


def box_from_mask(mask: Any) -> Optional[List[int]]:
    """Tight inclusive box ``[x1, y1, x2, y2]`` of the foreground, or ``None`` if empty.

    Same convention as the corrected ``gt_box`` (inclusive max coordinates).
    """
    arr = to_bool_mask(mask)
    ys, xs = np.nonzero(arr)
    if xs.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
