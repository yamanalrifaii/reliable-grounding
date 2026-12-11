"""Parse MedReasoner output exactly as upstream, plus token spans for the entropy signals.

Upstream (PRIS-CV/MedReasoner @ 920fc2cf09f3620fcd33bdc62ba5db7d538b5662):

* ``eval/utils.py`` L7-L29 ``extract_think_bbox_points``: first
  ``<think>(.*?)</think>``; first ``<answer>\\s*({.*?})\\s*</answer>``
  (DOTALL); ``'`` -> ``"``; ``json.JSONDecoder().raw_decode``; ``bbox``,
  ``points_1``, ``points_2`` read with ``.get``. :func:`extract_think_bbox_points`
  is a line-for-line port (it raises where upstream raises).
* ``eval/eval.py`` L147-L155: any exception while extracting *or* while
  computing IoU/pDice (``compute_iou`` unpacks 4 numbers, ``compute_pdice``
  needs two 2-D numeric points) marks the item ``think="error"`` with
  ``bbox=None, points=None``; ``eval/statistic.py`` L200 then asserts both are
  present, so the item gets Dice 0 for every prompt mode (L229-L231).

:func:`parse_answer` returns that same accept/reject decision as data
(``ok`` and the reason) instead of raising. Two deliberate, documented
tightenings, which no well-formed answer hits: booleans and non-finite numbers
(Python's ``json`` accepts ``NaN``/``Infinity``, and reads ``1e999`` as inf) are
rejected, because the prediction schema stores finite numbers only. An
integer too large for a float (309+ digits) is rejected the same way; there
upstream agrees, since ``compute_iou``/``compute_pdice`` raise ``OverflowError``
on it and ``eval.py`` scores the item as an error.

Token spans: :func:`answer_token_spans` locates the *same* (first) answer
match in the concatenated token strings and returns the indices of the
coordinate-digit tokens (digits inside ``[...]`` within that JSON object) and
of the whole ``<answer>...</answer>`` block. ``inference.common``'s
``coordinate_token_indices`` uses the *last* ``<answer>``; using the first
keeps the entropy on exactly the coordinates that were parsed and segmented.

PACE support (plan §11.1): :func:`answer_numbers` maps every coordinate digit
of that same answer to one of the 8 coordinates (:data:`COORD_NAMES`) and to
its place value; :func:`coordinates_match` checks the mapping against the
parsed answer. :mod:`.sidecars` (:func:`.sidecars.build_coord_tokens`) joins
this with the per-token log-probs.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

#: eval/utils.py L10
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
#: eval/utils.py L16
ANSWER_RE = re.compile(r"<answer>\s*({.*?})\s*</answer>", re.DOTALL)

_BRACKETS = re.compile(r"\[[^\[\]]*\]")
_DIGIT = re.compile(r"[0-9]")


def extract_think_bbox_points(predict_str: str, think: str = "True") -> Tuple[Optional[str], Any, List[Any]]:
    """Port of upstream ``eval/utils.py`` L7-L29 (same regexes, same exceptions)."""
    if think == "True":
        think_match = THINK_RE.search(predict_str)
        think_text = think_match.group(1).strip() if think_match else None
    else:
        think_text = ""
    answer_match = ANSWER_RE.search(predict_str)
    answer_str = answer_match.group(1).strip().replace("'", '"')  # AttributeError if no match, as upstream
    decoder = json.JSONDecoder()
    answer_json, _ = decoder.raw_decode(answer_str)
    pred_bbox = answer_json.get("bbox", None)
    pred_point1 = answer_json.get("points_1")
    pred_point2 = answer_json.get("points_2")
    return think_text, pred_bbox, [pred_point1, pred_point2]


@dataclass
class ParsedAnswer:
    """Outcome of :func:`parse_answer`.

    ``box`` is exactly as emitted (may have x1 > x2); it is what MedSAM2 gets.
    ``ok`` is False when upstream would have scored the item as an error
    (``reason`` says why); ``box``/``points`` are then ``None``.
    """

    ok: bool
    think: Optional[str]
    box: Optional[List[float]]
    points: Optional[List[List[float]]]
    reason: Optional[str]

    @property
    def sorted_box(self) -> Optional[List[float]]:
        """``[min x, min y, max x, max y]`` of :attr:`box` (for the record; rgcal rejects x1 > x2)."""
        if self.box is None:
            return None
        x1, y1, x2, y2 = self.box
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]

    @property
    def box_inverted(self) -> Optional[bool]:
        if self.box is None:
            return None
        return bool(self.box[0] > self.box[2] or self.box[1] > self.box[3])


def _number(v: Any) -> Optional[float]:
    """``float(v)`` for a finite JSON number; ``None`` for anything else (bool, inf/NaN, an int beyond float range)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:  # json gives a Python int for e.g. a 400-digit literal
        return None
    return f if math.isfinite(f) else None


def _numbers(v: Any, n: int) -> Optional[List[float]]:
    if not isinstance(v, (list, tuple)) or len(v) != n:
        return None
    out = [_number(x) for x in v]
    return None if any(x is None for x in out) else [float(x) for x in out]  # type: ignore[misc]


def parse_answer(text: str) -> ParsedAnswer:
    """Upstream extraction + the validity upstream implicitly requires, without raising."""
    think_match = THINK_RE.search(text or "")
    think = think_match.group(1).strip() if think_match else None
    try:
        _, bbox, (p1, p2) = extract_think_bbox_points(text or "", "True")
    except AttributeError:
        return ParsedAnswer(False, think, None, None, "no <answer>{...}</answer> block")
    except (ValueError, TypeError) as exc:  # json.JSONDecodeError is a ValueError
        return ParsedAnswer(False, think, None, None, f"answer is not valid JSON: {exc}")
    except Exception as exc:  # noqa: BLE001 - e.g. raw_decode returned a non-dict (no .get)
        return ParsedAnswer(False, think, None, None, f"answer could not be read: {type(exc).__name__}: {exc}")
    box = _numbers(bbox, 4)
    if box is None:
        return ParsedAnswer(False, think, None, None, f"bbox is not 4 finite numbers: {bbox!r}"[:300])
    pts = [_numbers(p1, 2), _numbers(p2, 2)]
    if pts[0] is None or pts[1] is None:
        return ParsedAnswer(False, think, None, None, f"points_1/points_2 are not [x, y] numbers: {p1!r}, {p2!r}"[:300])
    return ParsedAnswer(True, think, box, [pts[0], pts[1]], None)


def _chars_to_tokens(tokens: Sequence[str], selected: np.ndarray) -> List[int]:
    out, offset = [], 0
    for i, tok in enumerate(tokens):
        end = offset + len(tok)
        if end > offset and selected[offset:end].any():
            out.append(i)
        offset = end
    return out


def answer_token_spans(tokens: Sequence[str]) -> Tuple[List[int], List[int]]:
    """``(coordinate_digit_token_indices, answer_block_token_indices)`` for the first answer.

    Works on ``"".join(tokens)``; per-token strings must preserve ASCII
    (tokenizer ``decode`` of single ids does; a split multi-byte character
    only shifts offsets inside the think text, never the ASCII answer).
    Both lists are empty when there is no answer match.
    """
    joined = "".join(tokens)
    m = ANSWER_RE.search(joined)
    if m is None:
        return [], []
    coord = np.zeros(len(joined), dtype=bool)
    lo, hi = m.start(1), m.end(1)
    for b in _BRACKETS.finditer(joined, lo, hi):
        for d in _DIGIT.finditer(joined, b.start(), b.end()):
            coord[d.start()] = True
    block = np.zeros(len(joined), dtype=bool)
    block[m.start(0):m.end(0)] = True
    return _chars_to_tokens(tokens, coord), _chars_to_tokens(tokens, block)


#: The 8 answer coordinates in PACE order (plan §11.1): bbox x1, y1, x2, y2; points_1 x, y; points_2 x, y.
COORD_NAMES: Tuple[str, ...] = (
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "points_1_x", "points_1_y", "points_2_x", "points_2_y",
)
#: answer key -> (first coordinate index, number of values)
_KEY_SLOTS = {"bbox": (0, 4), "points_1": (4, 2), "points_2": (6, 2)}
#: A JSON-style number; group 1 integer digits, 2 fraction digits, 3 exponent digits.
_NUMBER = re.compile(r"-?([0-9]+)(?:\.([0-9]+))?(?:[eE][+-]?([0-9]+))?")
#: The quoted key immediately before a list (``'bbox': [`` / ``"bbox": [``), searched up to the ``[``.
_KEY_BEFORE = re.compile(r"[\"']([^\"']*)[\"']\s*:\s*\Z")


@dataclass
class AnswerNumber:
    """One number inside a ``[...]`` list of the first answer's JSON object.

    ``coord`` is its index in :data:`COORD_NAMES` (``None`` when the number is
    not one of the 8 coordinates the parser reads). ``digits`` lists every
    digit character as ``(offset, place)``: ``offset`` into the analysed text,
    ``place`` the power of ten the digit stands for (integer digits
    ``L-1 ... 0`` most significant first, fraction digits ``-1, -2, ...``;
    ``None`` for exponent digits).
    """

    coord: Optional[int]
    key: Optional[str]
    text: str
    start: int
    end: int
    digits: List[Tuple[int, Optional[int]]]

    @property
    def value(self) -> float:
        return float(self.text)


def _first_object_end(text: str, m: "re.Match[str]") -> int:
    """End offset of the JSON object ``raw_decode`` reads from the answer group (the group end on failure)."""
    try:
        _, end = json.JSONDecoder().raw_decode(m.group(1).strip().replace("'", '"'))
    except (ValueError, TypeError):
        return m.end(1)
    return m.start(1) + end  # the group starts with "{", so strip() removes nothing in front


def answer_numbers(text: str) -> List[AnswerNumber]:
    """Numbers inside ``[...]`` of the first ``<answer>{...}</answer>``, with coordinate slots and digit places.

    The digit characters covered are exactly those :func:`answer_token_spans`
    marks as coordinate digits. A list is assigned to coordinates when it is
    the value of ``bbox``/``points_1``/``points_2`` inside the JSON object that
    upstream's ``raw_decode`` reads (the last occurrence of a repeated key,
    since JSON objects keep the last value) and holds exactly 4/2/2 numbers;
    :func:`coordinates_match` then checks the mapping against the parsed
    answer. ``text`` is usually ``"".join(tokens)``.
    """
    m = ANSWER_RE.search(text)
    if m is None:
        return []
    lo, hi = m.start(1), m.end(1)
    obj_end = _first_object_end(text, m)
    lists = []
    for b in _BRACKETS.finditer(text, lo, hi):
        km = _KEY_BEFORE.search(text, lo, b.start()) if b.end() <= obj_end else None
        nums = list(_NUMBER.finditer(text, b.start(), b.end()))
        lists.append((km.group(1) if km else None, nums))
    last_of_key = {key: i for i, (key, _) in enumerate(lists) if key in _KEY_SLOTS}
    out: List[AnswerNumber] = []
    for i, (key, nums) in enumerate(lists):
        slot = _KEY_SLOTS.get(key) if key is not None and last_of_key.get(key) == i else None
        mapped = slot is not None and len(nums) == slot[1]
        for j, nm in enumerate(nums):
            digits: List[Tuple[int, Optional[int]]] = []
            n_int = nm.end(1) - nm.start(1)
            digits.extend((nm.start(1) + d, n_int - 1 - d) for d in range(n_int))
            if nm.group(2) is not None:
                digits.extend((nm.start(2) + d, -1 - d) for d in range(nm.end(2) - nm.start(2)))
            if nm.group(3) is not None:
                digits.extend((nm.start(3) + d, None) for d in range(nm.end(3) - nm.start(3)))
            out.append(AnswerNumber(slot[0] + j if mapped else None, key, nm.group(0), nm.start(), nm.end(),
                                    digits))
    return out


def coordinates_match(numbers: Sequence[AnswerNumber], parsed: ParsedAnswer) -> Optional[bool]:
    """Whether the 8 mapped numbers are exactly the parsed raw box and points (``None`` if parsing failed)."""
    if not parsed.ok or parsed.box is None or parsed.points is None:
        return None
    want = list(parsed.box) + list(parsed.points[0]) + list(parsed.points[1])
    got: List[Optional[float]] = [None] * len(COORD_NAMES)
    for n in numbers:
        if n.coord is not None:
            if got[n.coord] is not None:
                return False
            got[n.coord] = n.value
    return all(g is not None and g == w for g, w in zip(got, want))


def think_token_span(tokens: Sequence[str]) -> List[int]:
    """Token indices of the first ``<think>...</think>`` body (empty if absent)."""
    joined = "".join(tokens)
    m = THINK_RE.search(joined)
    if m is None:
        return []
    sel = np.zeros(len(joined), dtype=bool)
    sel[m.start(1):m.end(1)] = True
    return _chars_to_tokens(tokens, sel)
