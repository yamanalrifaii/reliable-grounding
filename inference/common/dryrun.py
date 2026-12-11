"""Synthetic model stub for ``--dry-run``: exercises an adapter's whole I/O path without a model.

:class:`DryRunModel` produces deterministic (seeded per ``item_id`` and
``sample_idx``) outputs shaped like the real models':

* :meth:`DryRunModel.generate` - raw text in a chosen format plus per-token
  top-k log-probs, also available in the two engine formats adapters parse
  (:meth:`StubGeneration.openai_content` for ``vllm serve``,
  :meth:`StubGeneration.vllm_logprobs` for offline vLLM).
* :meth:`DryRunModel.segment` - SAM-style multimask output at the decoder's
  resolution (default 256x256, to exercise the resize to 840) with
  predicted IoUs.
* :meth:`DryRunModel.maybe_fail` - raises :class:`DryRunError` with
  probability ``fail_prob`` (tests error capture).

Failure modes are injected on purpose: a missing answer / no ``[SEG]``
(``no_answer_prob``), a box outside the 840 frame (``oob_prob``, scaled like
the U-MRG target bug), and empty masks (``empty_mask_prob``).

``python -m inference.common.dryrun`` runs a complete reference adapter on
this stub ("dryrun-stub"), validates the run against the schema, and exits
non-zero if it is invalid. Adapter authors can copy its structure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .entropy import TokenLogprobs
from .items import Item
from .paths import FRAME_SIZE

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\d|[A-Za-z]+|\s+|.", re.S)

TextFormat = Union[str, Callable[[np.random.Generator, Item, Optional[List[int]], Optional[List[List[int]]], bool], str]]


class DryRunError(RuntimeError):
    """Synthetic failure raised by :meth:`DryRunModel.maybe_fail`."""


@dataclass
class StubLogprob:
    """Mimics ``vllm.sequence.Logprob``."""

    logprob: float
    rank: Optional[int] = None
    decoded_token: Optional[str] = None


@dataclass
class StubGeneration:
    """Output of :meth:`DryRunModel.generate`."""

    text: str
    token_logprobs: TokenLogprobs
    token_ids: List[int]
    alt_ids: List[List[int]]
    box: Optional[List[int]]
    points: Optional[List[List[int]]]
    emitted: bool

    def openai_content(self) -> List[Dict[str, Any]]:
        """``choices[0].logprobs.content`` as ``vllm serve`` returns it (top-k excludes nothing)."""
        tl = self.token_logprobs
        out = []
        for t, tok in enumerate(tl.tokens):
            alts = [{"token": tok if aid == self.token_ids[t] else f"<alt{aid}>", "logprob": lp}
                    for aid, lp in zip(self.alt_ids[t], tl.top[t])]
            out.append({"token": tok, "logprob": tl.logprobs[t], "top_logprobs": alts})
        return out

    def vllm_logprobs(self) -> Tuple[List[Dict[int, StubLogprob]], List[int]]:
        """``(CompletionOutput.logprobs, CompletionOutput.token_ids)`` as offline vLLM returns them.

        Layout of vLLM 0.8.5 V1 ``LogprobsProcessor._make_logprob_dict``
        (``vllm/v1/engine/logprobs.py``): the sampled token's entry comes
        first, then the top-k in rank order; a sampled token that is also in
        the top-k keeps its first position and its top-k rank (dict update),
        so a step has k entries, or k + 1 when the sampled token is outside
        the top-k.
        """
        tl = self.token_logprobs
        steps = []
        for t, tok in enumerate(tl.tokens):
            chosen = self.token_ids[t]
            ranked = list(zip(self.alt_ids[t], tl.top[t]))
            rank_of = {aid: r for r, (aid, _) in enumerate(ranked, 1)}
            step = {chosen: StubLogprob(tl.logprobs[t], rank_of.get(chosen), tok)}
            for rank, (aid, lp) in enumerate(ranked, 1):
                step[aid] = StubLogprob(lp, rank, tok if aid == chosen else f"<alt{aid}>")
            steps.append(step)
        return steps, list(self.token_ids)


@dataclass
class StubSegmentation:
    """Output of :meth:`DryRunModel.segment`: ``masks`` (M, h, w) bool, ``iou_predictions`` (M,)."""

    masks: np.ndarray
    iou_predictions: np.ndarray

    def best(self) -> Tuple[np.ndarray, float]:
        """Mask with the highest predicted IoU (MedReasoner ``statistic.py`` keeps ``argmax(scores)``)."""
        i = int(np.argmax(self.iou_predictions))
        return self.masks[i], float(self.iou_predictions[i])


def _medreasoner_text(rng: np.random.Generator, item: Item, box, points, emitted: bool) -> str:
    think = f"<think> The question points to the {item.get('category', 'target')} region; it is located by its shape and intensity. </think>"
    if not emitted:
        return think
    answer = json.dumps({"bbox": box, "points_1": points[0], "points_2": points[1]})
    return f"{think}<answer>{answer}</answer>"


def _seg_token_text(token: str) -> Callable[..., str]:
    def fmt(rng: np.random.Generator, item: Item, box, points, emitted: bool) -> str:
        return f"Sure, it is {token}." if emitted else "Sorry, I cannot find the target in this image."
    return fmt


TEXT_FORMATS: Dict[str, Callable[..., str]] = {
    "medreasoner": _medreasoner_text,
    "seg_token": _seg_token_text("[SEG]"),
    "seg_token_angle": _seg_token_text("<SEG>"),
}


class DryRunModel:
    """Deterministic synthetic model (see module docstring).

    Args:
        seed: global seed; outputs depend only on (seed, item_id, sample_idx).
        top_k: number of log-probs per generated token.
        text_format: ``"medreasoner"`` (``<think>..</think><answer>{json}</answer>``),
            ``"seg_token"`` (``[SEG]``), ``"seg_token_angle"`` (``<SEG>``), or a
            callable ``(rng, item, box, points, emitted) -> str``.
        out_hw: (h, w) of the synthetic decoder masks.
        fail_prob, no_answer_prob, oob_prob, empty_mask_prob: injected failures.
    """

    def __init__(
        self,
        seed: int = 0,
        *,
        top_k: int = 20,
        text_format: TextFormat = "medreasoner",
        out_hw: Tuple[int, int] = (256, 256),
        fail_prob: float = 0.0,
        no_answer_prob: float = 0.05,
        oob_prob: float = 0.05,
        empty_mask_prob: float = 0.03,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.seed, self.top_k, self.out_hw = seed, top_k, out_hw
        self.fail_prob, self.no_answer_prob = fail_prob, no_answer_prob
        self.oob_prob, self.empty_mask_prob = oob_prob, empty_mask_prob
        self._format = TEXT_FORMATS[text_format] if isinstance(text_format, str) else text_format

    def rng(self, item_id: str, sample_idx: int, purpose: str) -> np.random.Generator:
        digest = hashlib.sha256(f"{self.seed}|{item_id}|{sample_idx}|{purpose}".encode("utf-8")).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "little"))

    def maybe_fail(self, item: Item, sample_idx: int = 0) -> None:
        if self.fail_prob > 0 and self.rng(item["item_id"], sample_idx, "fail").random() < self.fail_prob:
            raise DryRunError(f"synthetic failure for {item['item_id']!r} sample {sample_idx}")

    # ------------------------------------------------------------------ text

    def _intended_box(self, rng: np.random.Generator, item: Item, sample_idx: int) -> Tuple[List[int], List[List[int]]]:
        gt = item.get("gt_box") or [FRAME_SIZE * 0.35, FRAME_SIZE * 0.35, FRAME_SIZE * 0.65, FRAME_SIZE * 0.65]
        x1, y1, x2, y2 = (float(v) for v in gt)
        w, h = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
        sigma = 0.05 if sample_idx == 0 else 0.15
        x1, x2 = sorted((x1 + rng.normal(0, sigma) * w, x2 + rng.normal(0, sigma) * w))
        y1, y2 = sorted((y1 + rng.normal(0, sigma) * h, y2 + rng.normal(0, sigma) * h))
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(FRAME_SIZE - 1.0, max(x2, x1 + 2)), min(FRAME_SIZE - 1.0, max(y2, y1 + 2))
        if rng.random() < self.oob_prob:  # mimic the x(1024/W) target bug
            sx, sy = item.get("scale_factor") or (2.0, 2.0)
            x1, x2, y1, y2 = x1 * sx, x2 * sx, y1 * sy, y2 * sy
        box = [int(round(v)) for v in (x1, y1, x2, y2)]
        pts = [[int(rng.uniform(box[0], box[2] + 1)), int(rng.uniform(box[1], box[3] + 1))] for _ in range(2)]
        return box, pts

    def _token_logprobs(self, rng: np.random.Generator, tokens: Sequence[str]) -> Tuple[TokenLogprobs, List[int], List[List[int]]]:
        """Random top-k distribution per token; the chosen token is not always ranked first."""
        chosen, top, ids, alt_ids = [], [], [], []
        for t, tok in enumerate(tokens):
            conf = rng.beta(2.0, 1.0) if tok.isdigit() else rng.beta(5.0, 1.0)
            p_chosen = float(np.clip(conf, 0.05, 0.999))
            tail = float(rng.uniform(0.0, 0.1)) * (1.0 - p_chosen)
            alts = rng.dirichlet(np.ones(self.top_k - 1)) * (1.0 - p_chosen - tail) if self.top_k > 1 else np.zeros(0)
            probs = np.concatenate([[p_chosen], alts])
            lps = np.log(np.clip(probs, 1e-12, 1.0))
            order = np.argsort(-lps, kind="stable")
            stable = int.from_bytes(hashlib.sha1(tok.encode("utf-8")).digest()[:4], "little")
            tok_id = 1000 + (int(tok) if tok.isdigit() else 10 + stable % 50000)
            all_ids = [tok_id] + [100000 + 50 * t + j for j in range(1, self.top_k)]
            chosen.append(float(lps[0]))
            top.append([float(lps[i]) for i in order])
            alt_ids.append([all_ids[i] for i in order])
            ids.append(tok_id)
        return TokenLogprobs(list(tokens), chosen, top, k=self.top_k), ids, alt_ids

    def generate(self, item: Item, sample_idx: int = 0, prompt: Optional[str] = None, image: Any = None) -> StubGeneration:
        """Synthetic generation for one chain. ``prompt``/``image`` are accepted and ignored."""
        rng = self.rng(item["item_id"], sample_idx, "generate")
        emitted = rng.random() >= self.no_answer_prob
        box, points = self._intended_box(rng, item, sample_idx)
        text = self._format(rng, item, box, points, emitted)
        tokens = _TOKEN_RE.findall(text)
        tl, ids, alt_ids = self._token_logprobs(rng, tokens)
        return StubGeneration(text, tl, ids, alt_ids, box if emitted else None, points if emitted else None, emitted)

    # ------------------------------------------------------------------ masks

    def segment(
        self,
        item: Item,
        sample_idx: int = 0,
        box: Optional[Sequence[float]] = None,
        points: Optional[Sequence[Sequence[float]]] = None,
        image: Any = None,
        multimask: int = 3,
    ) -> StubSegmentation:
        """Synthetic multimask decoder output at ``out_hw`` for a box/points prompt in the 840 frame."""
        rng = self.rng(item["item_id"], sample_idx, "segment")
        h, w = self.out_hw
        if box is None:
            src = item.get("gt_box") or [FRAME_SIZE * 0.4, FRAME_SIZE * 0.4, FRAME_SIZE * 0.6, FRAME_SIZE * 0.6]
            box = [float(v) for v in src]
        sx, sy = w / FRAME_SIZE, h / FRAME_SIZE
        x1, y1, x2, y2 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        rx, ry = max((x2 - x1) / 2, 1.0), max((y2 - y1) / 2, 1.0)
        masks = []
        for m in range(multimask):
            shrink = 1.0 - 0.15 * m
            ell = ((xx - cx) / (rx * shrink)) ** 2 + ((yy - cy) / (ry * shrink)) ** 2 <= 1.0
            masks.append(ell)
        arr = np.stack(masks).astype(bool)
        if rng.random() < self.empty_mask_prob:
            arr[:] = False
        ious = np.clip(rng.uniform(0.4, 0.98, size=multimask) - (0.3 if not arr.any() else 0.0), 0.0, 1.0)
        return StubSegmentation(arr, ious.astype(np.float32))


# --------------------------------------------------------------------------- reference adapter

_ANSWER_RE = re.compile(r"<answer>\s*(\{.*?\})\s*</answer>", re.S)


def parse_medreasoner_answer(text: str) -> Tuple[Optional[List[float]], Optional[List[List[float]]]]:
    """Minimal parser for the stub's MedReasoner-format text (demo only; adapters mirror upstream)."""
    m = _ANSWER_RE.search(text)
    if not m:
        return None, None
    try:
        obj = json.loads(m.group(1).replace("'", '"'))
        box = [float(v) for v in obj["bbox"]]
        pts = [[float(v) for v in obj["points_1"]], [float(v) for v in obj["points_2"]]]
    except (KeyError, TypeError, ValueError):
        return None, None
    return (box, pts) if len(box) == 4 else (None, None)


def main(argv: Optional[List[str]] = None) -> int:
    """Reference adapter on the stub: ``python -m inference.common.dryrun --limit 5 --k-samples 2``."""
    from .cli import (
        add_common_args, image_cache_from_args, resolve_run_id, sample_indices_from_args,
        select_from_args, setup_logging,
    )
    from .loop import Prediction, run_loop
    from .writer import RunWriter, decoding_config, validate_run

    ap = argparse.ArgumentParser(prog="python -m inference.common.dryrun", description=main.__doc__)
    add_common_args(ap)
    ap.add_argument("--model", default="dryrun-stub", help="model name for runs/<model>/ (default: dryrun-stub)")
    args = ap.parse_args(argv)
    args.dry_run = True  # this entry point never loads a model
    setup_logging(args.log_level)

    items = select_from_args(args)
    cache = image_cache_from_args(args)
    stub = DryRunModel(seed=args.seed, top_k=20, fail_prob=args.dry_run_fail_prob)
    run_id = resolve_run_id(args)

    def infer(item: Item, sample_indices: List[int]) -> Dict[int, Prediction]:
        image = cache.load(item)  # real I/O: parquet -> PNG cache -> PIL
        if image.size != (FRAME_SIZE, FRAME_SIZE):
            raise ValueError(f"unexpected image size {image.size}")
        out = {}
        for s in sample_indices:
            stub.maybe_fail(item, s)
            gen = stub.generate(item, s, prompt=item.get("prompt_medreasoner"), image=image)
            # Exercise the engine-format path an adapter would use:
            tl = TokenLogprobs.from_openai(gen.openai_content(), k=stub.top_k)
            box, pts = parse_medreasoner_answer(gen.text)
            signals: Dict[str, Any] = dict(tl.signals())
            signals["x_parse_ok"] = box is not None
            mask = None
            if box is not None:
                seg = stub.segment(item, s, box=box, points=pts, image=image)
                mask, iou = seg.best()
                signals["seg_pred_iou"] = iou
                signals["seg_multimask_ious"] = seg.iou_predictions
            out[s] = Prediction(mask=mask, text=gen.text, pred_box=box, pred_points=pts, signals=signals)
        return out

    with RunWriter.for_run(
        args.runs_dir, args.model, run_id,
        weights="none (synthetic stub)",
        decoding=decoding_config(temperature=1.0, top_p=1.0, top_k=-1, max_new_tokens=256, K=args.k_samples),
        logprob_top_k=stub.top_k,
        entropy_estimator="lower",
        notes="dry run of inference.common with the synthetic stub",
        resume=not args.no_resume,
        retry_errors=not args.no_retry_errors,
        shard=args.shard,
        dry_run=True,
        code_files=[__file__],
    ) as writer:
        work = writer.pending(items, sample_indices_from_args(args))
        stats = run_loop(writer, work, infer, max_consecutive_errors=args.max_consecutive_errors)
    problems = validate_run(writer.run_dir)
    print(json.dumps({
        "run_dir": str(writer.run_dir), "items_selected": len(items), "items_run": stats.items,
        "records_written": stats.records, "errors": stats.errors, "n_items": writer.meta["n_items"],
        "problems": problems[:20],
    }, indent=2), file=sys.stdout)
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
