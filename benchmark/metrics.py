"""Metric definitions, replicated from MedReasoner's evaluation code.

Source: PRIS-CV/MedReasoner at commit ``920fc2cf09f3620fcd33bdc62ba5db7d538b5662``, files
``eval/utils.py``, ``eval/eval.py``, ``eval/vllm_eval.py`` and ``eval/statistic.py``. Line numbers
below refer to that commit (read-only copies were checked line by line; no upstream code is
imported or executed here).

How MedReasoner uses them:

- **IoU** and **pDice** are computed against the *released* ``reward_model.ground_truth``
  (``bbox_2d``, ``point_2d``): ``eval/eval.py`` L148-L151 (local reasoning model) and
  ``eval/vllm_eval.py`` L139-L145 (API/vLLM baselines). If parsing or scoring raises, both are set
  to 0 (``eval/eval.py`` L152-L155, ``eval/vllm_eval.py`` L146-L148), and failed items stay in the
  mean with 0 (``eval/statistic.py`` L81-L106, L123-L124, L160-L162).
- **Dice** is computed between the SAM-family mask and ``masks[0] / 255`` only
  (``eval/statistic.py`` L186, L195, L209/L218/L227); it never reads the box or point targets.
  Exceptions give Dice 0 (``eval/statistic.py`` L229-L231).
- Per-item values are rounded to 4 decimals before averaging (``eval/eval.py`` L166-L167,
  ``eval/statistic.py`` L233-L235). The functions here do **not** round.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

Box = Sequence[float]
Points = Sequence[Sequence[float]]

__all__ = ["box_iou", "dice", "disc_dice_from_pdice", "point_dice", "tight_box"]


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice between two binary masks, exactly as MedReasoner's ``compute_dice``.

    ``2 * |pred AND gt| / (|pred| + |gt| + 1e-6)`` (``eval/utils.py`` L73-L75).

    Empty-mask conventions (made explicit; they follow from the formula):

    - prediction empty (or no mask produced) -> 0.0;
    - both empty would give 0.0, but cannot occur: no U-MRG test mask is empty, and an empty
      ``gt`` raises ``ValueError`` here;
    - a perfect prediction of an ``n``-pixel mask gives ``2n / (2n + 1e-6) ~= 1 - 5e-7 / n``, which
      is **never exactly 1.0** here: float64 rounds it to 1.0 only from ``n = 2**33`` (~8.6e9), and an
      840 x 840 frame has at most 705,600 pixels (1 px: 0.9999995; 705,600 px:
      0.99999999999929). Do not compare Dice with ``== 1.0`` or use ``tau = 1`` with a strict
      ``dice < tau``: every perfect mask would count as a failure. On this frame a perfect mask
      scores above ``1 - 5e-7`` and any imperfect mask below ``1 - 7e-7``, so ``dice > 1 - 6e-7``
      tests for a perfect mask.

    Masks are compared as booleans (non-zero = foreground); for MedReasoner's {0, 1}-valued arrays
    (``gt_mask = mask / 255.0`` on a {0, 255} mask) this is the same sum.
    """
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"mask shapes differ: pred {p.shape} vs gt {g.shape}")
    g_sum = int(g.sum())
    if g_sum == 0:
        raise ValueError("GT mask is empty; U-MRG test masks never are")
    inter = int(np.logical_and(p, g).sum())
    return 2.0 * inter / (int(p.sum()) + g_sum + 1e-6)


def box_iou(pred: Box, gt: Box) -> float:
    """Box IoU, exactly as MedReasoner's ``compute_iou`` (``eval/utils.py`` L32-L40).

    Boxes are ``[x_min, y_min, x_max, y_max]`` in continuous coordinates: area is
    ``(x_max - x_min) * (y_max - y_min)`` with no ``+1``, and the denominator carries ``+1e-6``.
    No coordinate-order check is made (as upstream): a ``pred`` box with ``x_max < x_min`` or
    ``y_max < y_min`` has zero intersection with any ``gt`` box, so its IoU is 0 (``-0.0`` when its
    negative area makes the denominator negative; it compares equal to 0). Upstream applies this to
    the box exactly as the model emitted it. Records whose ``pred_box`` was sorted for the schema
    keep that box in ``signals["x_pred_box_raw"]``, and :mod:`benchmark.score` scores that one, so
    the IoU of an inverted box is 0 there too.
    """
    x1_min, y1_min, x1_max, y1_max = (float(v) for v in pred)
    x2_min, y2_min, x2_max, y2_max = (float(v) for v in gt)
    inter_xmin, inter_ymin = max(x1_min, x2_min), max(y1_min, y2_min)
    inter_xmax, inter_ymax = min(x1_max, x2_max), min(y1_max, y2_max)
    inter_area = max(0.0, inter_xmax - inter_xmin) * max(0.0, inter_ymax - inter_ymin)
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    return inter_area / (area1 + area2 - inter_area + 1e-6)


def _circle(p1: Sequence[float], p2: Sequence[float]) -> tuple[float, float, float]:
    """Circle with ``p1 p2`` as diameter (``eval/utils.py`` L43-L47)."""
    cx = (p1[0] + p2[0]) / 2
    cy = (p1[1] + p2[1]) / 2
    r = float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float))) / 2
    return cx, cy, r


def _lens_area(r1: float, r2: float, d: float) -> float:
    """Intersection area of two circles at centre distance ``d`` (``eval/utils.py`` L49-L60).

    One deliberate deviation: the ``acos`` arguments are clipped to [-1, 1]. Upstream they can
    leave that range by floating-point rounding when the circles are almost tangent; ``math.acos``
    then raises and MedReasoner records IoU = pDice = 0 for the item. Here the geometrically
    correct value is returned instead.
    """
    if d >= r1 + r2:  # no overlap
        return 0.0
    if d <= abs(r1 - r2):  # one inside the other
        return math.pi * min(r1, r2) ** 2
    c1 = min(1.0, max(-1.0, (d**2 + r1**2 - r2**2) / (2 * d * r1)))
    c2 = min(1.0, max(-1.0, (d**2 + r2**2 - r1**2) / (2 * d * r2)))
    part1 = r1**2 * math.acos(c1)
    part2 = r2**2 * math.acos(c2)
    part3 = 0.5 * math.sqrt(max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)))
    return part1 + part2 - part3


def point_dice(pred: Points, gt: Points) -> float:
    """pDice, exactly as MedReasoner's ``compute_pdice`` (``eval/utils.py`` L42-L71).

    Each pair of points defines a circle whose diameter is the segment between them, and the value
    is ``2 * inter / (union + 1e-5)`` with ``union = area_pred + area_gt - inter`` (L66-L70).

    **Upstream discrepancy, replicated as is.** The paper defines pDice as the Dice of the two
    discs, ``2 * inter / (area_pred + area_gt)`` (arXiv 2508.08177, Sec. 4.3 and Appendix), but the
    code divides by the *union*. The coded value is therefore ``2 x IoU`` of the discs and ranges
    over [0, 2]: identical point pairs give ~2.0, not 1.0. The RL reward uses the same expression
    (``verl/utils/reward_score/med_grounding.py`` L305-L318). The reported pDice numbers come from
    this code, so it is kept for comparability; :func:`disc_dice_from_pdice` converts a value to the
    paper's definition.

    Only the first two points of each list are used (upstream indexes ``P[0]``, ``P[1]``).
    Identical points give radius 0 and pDice 0.
    """
    if len(pred) < 2 or len(gt) < 2:
        raise ValueError("pDice needs two points on each side")
    pcx, pcy, pr = _circle(pred[0], pred[1])
    gcx, gcy, gr = _circle(gt[0], gt[1])
    d = float(np.linalg.norm([pcx - gcx, pcy - gcy]))
    inter = _lens_area(pr, gr, d)
    union = math.pi * pr**2 + math.pi * gr**2 - inter
    return (2 * inter) / (union + 1e-5)


def disc_dice_from_pdice(pdice: float) -> float:
    """Convert MedReasoner's coded pDice (``2 x`` disc IoU) to the disc Dice the paper defines.

    With ``J = pdice / 2`` the disc IoU, Dice ``= 2J / (1 + J) = 2 * pdice / (2 + pdice)``
    (exact up to the 1e-5 in the upstream denominator). Maps [0, 2] onto [0, 1] monotonically, so
    rankings by either value agree.
    """
    return 2.0 * pdice / (2.0 + pdice)


def tight_box(mask: np.ndarray) -> list[int] | None:
    """Inclusive tight box ``[x_min, y_min, x_max, y_max]`` of a mask (``None`` if empty).

    Inclusive maxima are the convention of the released U-MRG ``bbox_2d`` (audit: the 1,833
    correctly scaled items match the inclusive tight box within 2 px).
    """
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if xs.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
