"""Shared machinery of the three ``<SEG>``-token adapters: LISA, MedPLIB and Citrus-V.

All three models decode the same way (LISA, Lai et al., CVPR 2024). A
multimodal LLM generates text. When it emits a special segmentation token
(``[SEG]`` or ``<SEG>``), a hidden state at that token is projected into a
SAM-family mask decoder. This module holds the parts that need neither torch
nor an upstream checkout, so ``--dry-run`` exercises them on a laptop and the
real runs use the very same code on the GPU machine:

* prompt templates (:data:`PROMPT_TEMPLATES`, :func:`instruction`), including
  plan §4.7's explicit-category prompt;
* sampling settings and per-chain seeds (:class:`Sampling`, :func:`chain_seed`);
* token statistics from *raw* (untempered) logits (:class:`StepStats`), from
  numpy (:func:`step_stats_numpy`, dry run and tests) or torch
  (:func:`step_stats_torch`, GPU; imported lazily);
* turning one generated chain into a schema record (:class:`ChainOutput`,
  :func:`chain_to_prediction`), including the alternative-threshold mask and
  ``.npy`` side files;
* the shared driver :func:`run_adapter` (item selection, image cache, writer,
  K chains per item, per-chain error capture, final validation);
* synthetic chains for ``--dry-run`` (:class:`StubVocab`,
  :func:`stub_step_logits`, :func:`stub_mask_logits`).

It lives in ``inference/lisa`` because LISA is the common ancestor of the
pattern (MedPLIB is a LISA fork; Citrus-V follows Sa2VA/LISA). It belongs in
``inference/common`` once that package can be changed.

Signal definitions (all from the raw next-token distribution, in nats):

* ``seq_logprob``: sum of the log-probs of every generated token, the final
  EOS included when one was generated.
* ``mean_token_entropy``: mean over generated tokens of the ``"lower"``
  top-k entropy estimate (``logprob_top_k`` in ``meta.json``), comparable with
  the vLLM-served models. ``x_mean_token_entropy_exact`` is the exact
  full-vocabulary value, available here because the adapters see full logits.
* ``seg_token_prob``: P(seg token) at the step where it was first emitted;
  if it was never emitted, the largest P(seg token) over all generation steps
  ("could have been emitted"). ``x_seg_token_prob_max`` is always the maximum.
* ``coord_token_entropy`` is null: these models emit no coordinates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from inference.common.cli import image_cache_from_args, resolve_run_id, sample_indices_from_args
from inference.common.entropy import DEFAULT_ESTIMATOR, TokenLogprobs, log_softmax
from inference.common.items import Item, read_items, select_items
from inference.common.loop import Prediction, run_loop
from inference.common.masks import encode_mask_png, resize_nearest, to_bool_mask
from inference.common.runtime import format_exception, format_traceback
from inference.common.writer import RunWriter, decoding_config, validate_run

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- prompts

#: Instruction templates around the U-MRG query (``{query}``) or the item's
#: category (``{category}``). Each adapter adds its own image placeholder and
#: chat template on top.
#:
#: * ``reasonseg``: LISA's ReasonSeg evaluation prompt for sentence queries,
#:   ``"<image>\n {sent} Please output segmentation mask."``
#:   (JIA-Lab-research/LISA@3cb2d43 ``utils/dataset.py`` L394-399; also
#:   ``utils/utils.py`` ``LONG_QUESTION_LIST`` L25-28).
#: * ``mecovqa``: MedPLIB's MeCoVQA-G grounding template "Please generate a mask
#:   that {X} in this image." (one of the five templates in
#:   ``MeCoVQA_Grounding_test.json``), with the explicit target ``{X}`` replaced
#:   by a reference to the answer of the implicit question, so the target is
#:   never named.
#: * ``explicit-category``: plan §4.7's explicit-category prompt in MeCoVQA-G's
#:   own phrasing, "Please generate a mask that segments the {category} in
#:   this image.", which names the target (``items.jsonl`` ``category`` with
#:   ``_`` -> space) instead of asking the question. Secondary analysis only.
#: * ``query``: the U-MRG question verbatim (does the model emit the seg token
#:   unprompted?).
PROMPT_TEMPLATES: Dict[str, str] = {
    "reasonseg": "{query} Please output segmentation mask.",
    "mecovqa": "{query} Please generate a mask that segments the answer to this question in this image.",
    "explicit-category": "Please generate a mask that segments the {category} in this image.",
    "query": "{query}",
}

#: Placeholders an instruction format may use.
PLACEHOLDERS: Tuple[str, ...] = ("{query}", "{category}")
_PLACEHOLDER_RE = re.compile(r"\{(query|category)\}")


def resolve_prompt_format(template: str, prompt_format: Optional[str] = None) -> str:
    """The instruction format string: ``prompt_format`` if given, else the named template.

    A format must contain ``{query}``, ``{category}`` or both.
    """
    fmt = prompt_format if prompt_format else PROMPT_TEMPLATES.get(template)
    if fmt is None:
        raise ValueError(f"unknown prompt template {template!r}; choose from {sorted(PROMPT_TEMPLATES)}")
    if not any(p in fmt for p in PLACEHOLDERS):
        raise ValueError("the prompt format must contain '{query}' and/or '{category}'")
    return fmt


def category_text(item: Mapping[str, Any]) -> str:
    """``{category}``: ``items.jsonl`` ``category`` with ``_`` replaced by a space (plan §4.7)."""
    category = str(item.get("category") or "").replace("_", " ")
    if not category.strip():
        raise ValueError(f"item {item.get('item_id')!r} has no category")
    return category


def instruction(item: Mapping[str, Any], fmt: str) -> str:
    """Fill ``{query}`` (the stripped clinical question) and ``{category}`` (:func:`category_text`).

    One pass over the format, so braces inside the filled values (one U-MRG
    query ends in ``"}]}``) are never treated as placeholders. A placeholder
    whose value is missing raises ``ValueError``.
    """
    values: Dict[str, str] = {}
    for name in set(_PLACEHOLDER_RE.findall(fmt)):
        if name == "query":
            values[name] = str(item.get("query") or "").strip()
            if not values[name]:
                raise ValueError(f"item {item.get('item_id')!r} has no query")
        else:
            values[name] = category_text(item)
    return _PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], fmt)


# --------------------------------------------------------------------------- sampling


@dataclass(frozen=True)
class Sampling:
    """Decoding of the sampled chains ``sample_idx >= 1``; ``sample_idx = 0`` is always greedy.

    ``top_k = 0`` disables top-k filtering in Hugging Face ``generate``.
    """

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    max_new_tokens: int = 512

    def __post_init__(self) -> None:
        if not self.temperature > 0:
            raise ValueError("temperature for sampled chains must be > 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0 or self.max_new_tokens < 1:
            raise ValueError("top_k must be >= 0 and max_new_tokens >= 1")

    def hf_kwargs(self, sample_idx: int) -> Dict[str, Any]:
        """Extra ``generate()`` kwargs: none for the greedy chain, sampling settings otherwise."""
        if sample_idx == 0:
            return {}
        return {"do_sample": True, "temperature": float(self.temperature), "top_p": float(self.top_p),
                "top_k": int(self.top_k)}


def chain_seed(seed: int, item_id: str, sample_idx: int) -> int:
    """Deterministic 31-bit seed per (run seed, item, chain), independent of order, sharding and resume."""
    digest = hashlib.sha256(f"{seed}|{item_id}|{sample_idx}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


# --------------------------------------------------------------------------- token statistics


@dataclass
class StepStats:
    """Compact per-step statistics of one generated chain (raw distribution, natural log).

    ``top[t]`` holds the top-k log-probs at step t plus the chosen token's when
    it fell outside the top-k (the convention of
    :meth:`inference.common.entropy.TokenLogprobs.from_logits`).
    """

    token_ids: List[int]
    tokens: List[str]
    chosen: List[float]
    top: List[List[float]]
    exact: Optional[List[float]]
    p_seg: List[float]
    k: int
    seg_token_id: Optional[int] = None

    def __post_init__(self) -> None:
        n = len(self.token_ids)
        if not (len(self.tokens) == len(self.chosen) == len(self.top) == n):
            raise ValueError("StepStats fields must have one entry per generated token")
        if self.exact is not None and len(self.exact) != n:
            raise ValueError("exact must have one entry per generated token")
        if self.p_seg and len(self.p_seg) != n:
            raise ValueError("p_seg must be empty or have one entry per generated token")

    def __len__(self) -> int:
        return len(self.token_ids)

    def token_logprobs(self) -> TokenLogprobs:
        return TokenLogprobs(list(self.tokens), list(self.chosen), [list(t) for t in self.top], k=self.k,
                             exact_entropy=None if self.exact is None else list(self.exact))

    def seg_steps(self) -> List[int]:
        if self.seg_token_id is None:
            return []
        return [t for t, tid in enumerate(self.token_ids) if tid == self.seg_token_id]


def _decode_all(token_ids: Sequence[int], decode: Optional[Callable[[int], str]]) -> List[str]:
    return [decode(int(t)) if decode is not None else str(int(t)) for t in token_ids]


def step_stats_numpy(
    logits: Any,
    token_ids: Sequence[int],
    seg_token_id: Optional[int],
    k: int = 20,
    decode: Optional[Callable[[int], str]] = None,
) -> StepStats:
    """:class:`StepStats` from a ``(T, V)`` array of raw logits (one row per generated token)."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(token_ids):
        raise ValueError(f"logits must be (T, V) with T = {len(token_ids)}, got {arr.shape}")
    chosen, top, exact, p_seg = [], [], [], []
    for row, tid in zip(arr, token_ids):
        lp = log_softmax(row)
        kk = min(int(k), lp.size)
        idx = np.argpartition(-lp, kk - 1)[:kk]
        observed = lp[idx].tolist()
        if int(tid) not in set(idx.tolist()):
            observed.append(float(lp[int(tid)]))
        p = np.exp(lp)
        exact.append(float(-np.sum(np.where(p > 0, p * lp, 0.0))))
        chosen.append(float(lp[int(tid)]))
        top.append(observed)
        if seg_token_id is not None and 0 <= seg_token_id < lp.size:
            p_seg.append(float(p[seg_token_id]))
    return StepStats([int(t) for t in token_ids], _decode_all(token_ids, decode), chosen, top, exact, p_seg,
                     int(k), seg_token_id)


def step_stats_torch(
    step_logits: Sequence[Any],
    token_ids: Sequence[int],
    seg_token_id: Optional[int],
    k: int = 20,
    decode: Optional[Callable[[int], str]] = None,
) -> StepStats:
    """:class:`StepStats` from per-step torch logits (each ``(V,)`` or ``(1, V)``), computed on device.

    Same definitions as :func:`step_stats_numpy` (verified against it only on
    CPU tensors; GPU behaviour is identical up to float64 rounding). Only the
    top-k, the chosen token and two scalars per step leave the GPU, so the
    152k-token Qwen vocabulary costs no host memory.
    """
    import torch  # local: only in model environments

    if len(step_logits) != len(token_ids):
        raise ValueError(f"{len(step_logits)} logit rows for {len(token_ids)} tokens")
    chosen, top, exact, p_seg = [], [], [], []
    with torch.no_grad():
        for row, tid in zip(step_logits, token_ids):
            lp = torch.log_softmax(row.detach().reshape(-1).double(), dim=-1)
            kk = min(int(k), lp.numel())
            vals, ids = torch.topk(lp, kk)
            observed = vals.tolist()
            if int(tid) not in set(ids.tolist()):
                observed.append(float(lp[int(tid)]))
            exact.append(float(torch.special.entr(lp.exp()).sum()))
            chosen.append(float(lp[int(tid)]))
            top.append(observed)
            if seg_token_id is not None and 0 <= seg_token_id < lp.numel():
                p_seg.append(float(lp[seg_token_id].exp()))
    return StepStats([int(t) for t in token_ids], _decode_all(token_ids, decode), chosen, top, exact, p_seg,
                     int(k), seg_token_id)


def token_signals(stats: Optional[StepStats], estimator: str = DEFAULT_ESTIMATOR) -> Dict[str, Any]:
    """Schema token signals plus ``x_`` extras from :class:`StepStats` (all null without stats)."""
    out: Dict[str, Any] = {
        "seq_logprob": None, "mean_token_entropy": None, "coord_token_entropy": None, "seg_token_prob": None,
        "x_mean_token_entropy_exact": None, "x_mean_token_logprob": None, "x_n_gen_tokens": None,
        "x_seg_token_prob_max": None, "x_seg_step": None, "x_n_seg_tokens": None,
    }
    if stats is None:
        return out
    n = len(stats)
    out["x_n_gen_tokens"] = n
    steps = stats.seg_steps()
    out["x_n_seg_tokens"] = len(steps)
    out["x_seg_step"] = steps[0] if steps else None
    if n == 0:
        return out
    sig = stats.token_logprobs().signals(estimator=estimator, coord_markers=None)
    out.update(sig)
    out["x_mean_token_logprob"] = sig["seq_logprob"] / n if sig["seq_logprob"] is not None else None
    if stats.exact is not None:
        out["x_mean_token_entropy_exact"] = float(np.mean(stats.exact))
    if stats.p_seg:
        out["x_seg_token_prob_max"] = float(max(stats.p_seg))
        out["seg_token_prob"] = float(stats.p_seg[steps[0]]) if steps else float(max(stats.p_seg))
    return out


# --------------------------------------------------------------------------- masks


def sigmoid(x: Any) -> np.ndarray:
    """Numerically stable logistic function in float64."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def threshold_logits(logits: Any, threshold: float) -> np.ndarray:
    """``sigmoid(logits) > threshold`` (numpy, float64)."""
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be in (0, 1)")
    return sigmoid(logits) > threshold


def upsample_bilinear(logits: Any, size: Tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a float map to ``size`` = (height, width) with Pillow (dry run only).

    The real adapters use the upstream ``F.interpolate`` calls instead.
    """
    from PIL import Image

    bilinear = getattr(Image, "Resampling", Image).BILINEAR
    arr = np.ascontiguousarray(np.asarray(logits, dtype=np.float32))
    img = Image.fromarray(arr).resize((int(size[1]), int(size[0])), bilinear)  # float32 -> mode "F"
    return np.asarray(img, dtype=np.float32)


def mask_signals(mask: Optional[np.ndarray], logits: Optional[np.ndarray]) -> Dict[str, Any]:
    """Mask-level extras: foreground fraction, mean foreground probability, peak probability."""
    out: Dict[str, Any] = {"x_mask_area_frac": None, "x_mask_fg_mean_prob": None, "x_mask_max_prob": None}
    if mask is None:
        return out
    m = to_bool_mask(mask)
    out["x_mask_area_frac"] = float(m.mean())
    if logits is not None:
        lg = np.asarray(logits, dtype=np.float64)
        if lg.shape != m.shape:
            raise ValueError(f"mask logits {lg.shape} and mask {m.shape} differ in shape")
        prob = sigmoid(lg)
        out["x_mask_max_prob"] = float(prob.max())
        if m.any():
            out["x_mask_fg_mean_prob"] = float(prob[m].mean())
    return out


def alt_mask_subdir(threshold: float) -> str:
    """Run sub-directory of the alternative-threshold masks, e.g. ``masks_alt_t0.5``."""
    return f"masks_alt_t{threshold:g}"


def _atomic_write(path: Path, writer_fn: Callable[[Any], None], suffix: str) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=suffix, dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            writer_fn(fh)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- chain -> record


@dataclass
class ChainOutput:
    """Everything one generated chain produced, in plain numpy/Python types.

    Attributes:
        text: raw generated text (special tokens kept, trailing EOS removed).
        seg_emitted: whether the seg token was actually generated.
        stats: per-step token statistics, or None (e.g. Citrus-V official mode).
        mask: bool (H, W) mask at the model's output resolution (square), or None
            when the model produced no mask.
        alt_mask: the same mask binarised at the alternative threshold, or None.
        mask_logits: float (H, W) pre-sigmoid logits matching ``mask``, for
            mask-level statistics; optional.
        seg_pred_iou: the mask decoder's own IoU prediction for ``mask``.
        extra: model-specific signals (schema keys or ``x_`` keys).
        aux: ``{signal_key: (subdir, array)}`` side arrays saved as
            ``<subdir>/<item_id_safe>__<s>.npy``; the relative path goes into
            ``signals[signal_key]`` (e.g. MedPLIB's ``router_logits_path``).
        latency_s: wall-clock seconds of this chain (set by the driver).
    """

    text: str
    seg_emitted: bool
    stats: Optional[StepStats] = None
    mask: Optional[np.ndarray] = None
    alt_mask: Optional[np.ndarray] = None
    mask_logits: Optional[np.ndarray] = None
    seg_pred_iou: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    aux: Dict[str, Tuple[str, np.ndarray]] = field(default_factory=dict)
    latency_s: Optional[float] = None


def chain_to_prediction(
    chain: ChainOutput,
    writer: RunWriter,
    item_id: str,
    sample_idx: int,
    *,
    alt_threshold: Optional[float] = None,
    estimator: str = DEFAULT_ESTIMATOR,
) -> Prediction:
    """Build the record for one chain; writes the alternative mask and ``.npy`` side files first."""
    signals: Dict[str, Any] = token_signals(chain.stats, estimator)
    signals["seg_pred_iou"] = None if chain.seg_pred_iou is None else float(chain.seg_pred_iou)
    signals.update(mask_signals(chain.mask, chain.mask_logits))
    if alt_threshold is not None:
        signals["x_alt_threshold"] = float(alt_threshold)
        signals["x_alt_mask_path"] = None
        signals["x_alt_mask_area_frac"] = None
        if chain.alt_mask is not None:
            alt = resize_nearest(chain.alt_mask)
            path, rel = writer.aux_path(item_id, sample_idx, alt_mask_subdir(alt_threshold), ".png")
            data = encode_mask_png(alt)
            _atomic_write(path, lambda fh: fh.write(data), ".png")
            signals["x_alt_mask_path"] = rel
            signals["x_alt_mask_area_frac"] = float(to_bool_mask(chain.alt_mask).mean())
    for key, (subdir, array) in chain.aux.items():
        path, rel = writer.aux_path(item_id, sample_idx, subdir, ".npy")
        arr = np.asarray(array)
        _atomic_write(path, lambda fh: np.save(fh, arr, allow_pickle=False), ".npy")
        signals[key] = rel
    signals.update(chain.extra)
    return Prediction(
        mask=chain.mask, text=chain.text, seg_emitted=bool(chain.seg_emitted), signals=signals,
        latency_s=chain.latency_s,
    )


# --------------------------------------------------------------------------- CLI


def add_seg_args(
    parser: argparse.ArgumentParser,
    *,
    template_default: str,
    max_new_tokens_default: int,
    alt_threshold_default: Optional[float],
    native_threshold: float,
    mask_threshold_default: float = 0.5,
) -> None:
    """Options shared by the three adapters (prompt, sampling, thresholds, validation).

    ``mask_threshold_default`` is the threshold of the recorded mask
    (``mask_path``, the only mask ``benchmark/score.py`` and ``rgcal`` read);
    adapters set it to the upstream model's own decision rule.
    """
    g = parser.add_argument_group("prompt and decoding (shared by the <SEG>-token adapters)")
    g.add_argument("--prompt-template", default=template_default, choices=sorted(PROMPT_TEMPLATES),
                   help=f"instruction wrapped around the U-MRG query (default: {template_default})")
    g.add_argument("--prompt-format", default=None,
                   help="custom instruction with '{query}' and/or '{category}' placeholders; overrides --prompt-template")
    g.add_argument("--max-new-tokens", type=int, default=max_new_tokens_default,
                   help=f"generation budget per chain (default: {max_new_tokens_default}, the upstream value)")
    g.add_argument("--temperature", type=float, default=1.0, help="temperature of the sampled chains 1..K (default 1.0)")
    g.add_argument("--top-p", type=float, default=1.0, help="nucleus top-p of the sampled chains (default 1.0 = off)")
    g.add_argument("--top-k", type=int, default=0, help="top-k of the sampled chains (default 0 = off)")
    g.add_argument("--gen-seed", type=int, default=42, help="run seed; each chain uses chain_seed(gen_seed, item_id, s)")
    g.add_argument("--logprob-top-k", type=int, default=20,
                   help="k of the top-k log-probs behind mean_token_entropy (default 20, as vLLM serves)")
    g.add_argument("--mask-threshold", type=float, default=mask_threshold_default,
                   help=f"probability threshold of the recorded mask (default {mask_threshold_default:g}; "
                        f"upstream native: {native_threshold:g})")
    g.add_argument("--alt-threshold", type=float, default=alt_threshold_default,
                   help="also save the mask binarised at this threshold under masks_alt_t<thr>/ "
                        f"(default: {alt_threshold_default}; pass a negative value to disable)")
    g.add_argument("--no-validate", action="store_true", help="skip the schema validation at the end of the run")


def sampling_from_args(args: argparse.Namespace) -> Sampling:
    return Sampling(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                    max_new_tokens=args.max_new_tokens)


def normalise_thresholds(args: argparse.Namespace) -> None:
    """Validate ``--mask-threshold``/``--alt-threshold`` in place (negative alt -> None)."""
    if not 0.0 < args.mask_threshold < 1.0:
        raise SystemExit("--mask-threshold must be in (0, 1)")
    if args.alt_threshold is not None and args.alt_threshold < 0:
        args.alt_threshold = None
    if args.alt_threshold is not None:
        if not 0.0 < args.alt_threshold < 1.0:
            raise SystemExit("--alt-threshold must be in (0, 1) or negative to disable")
        if math.isclose(args.alt_threshold, args.mask_threshold):
            args.alt_threshold = None


# --------------------------------------------------------------------------- driver


class Backend(Protocol):  # pragma: no cover - typing only
    """What :func:`run_adapter` needs from a model backend (real or dry run)."""

    def prepare(self, item: Item, image_path: Path, instruction_text: str) -> Any: ...

    def chain(self, prepared: Any, item: Item, sample_idx: int) -> ChainOutput: ...

    def recover(self) -> None: ...


@dataclass
class AdapterSpec:
    """Static description of an adapter run (goes into ``meta.json``)."""

    model: str
    weights: Any
    upstream: Dict[str, Any]
    notes: str
    decoding_extra: Dict[str, Any] = field(default_factory=dict)
    extra_meta: Dict[str, Any] = field(default_factory=dict)
    code_files: Sequence[str] = ()


def run_adapter(args: argparse.Namespace, spec: AdapterSpec, backend: Backend) -> int:
    """Select items, run every chain through ``backend`` and write the run; returns an exit code.

    The greedy chain is ``sample_idx = 0``; chains ``1..K`` use the sampling
    settings. A failing chain becomes an error record for that chain only (its
    traceback goes to ``errors.log``); a failure while preparing an item marks
    all of its chains (``run_loop``).
    """
    all_items = read_items(args.items)
    items = select_items(all_items, subset=args.subset, modality=args.modality, group6=args.group6,
                         sample=args.sample, seed=args.seed, limit=args.limit, shard=args.shard)
    cache = image_cache_from_args(args)
    fmt = resolve_prompt_format(args.prompt_template, args.prompt_format)
    decoding = decoding_config(
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, max_new_tokens=args.max_new_tokens,
        K=args.k_samples, sample0="greedy", gen_seed=args.gen_seed, prompt_format=fmt,
        mask_threshold=args.mask_threshold, alt_threshold=args.alt_threshold, **spec.decoding_extra,
    )
    extra_meta = {"x_upstream": spec.upstream, "x_prompt_template": args.prompt_template if not args.prompt_format else "custom",
                  "x_signal_definitions": "see inference/lisa/segtoken.py module docstring"}
    extra_meta.update(spec.extra_meta)
    with RunWriter.for_run(
        args.runs_dir, spec.model, resolve_run_id(args),
        weights=spec.weights, decoding=decoding, logprob_top_k=args.logprob_top_k,
        entropy_estimator=DEFAULT_ESTIMATOR, notes=spec.notes, extra_meta=extra_meta,
        item_ids=[it["item_id"] for it in all_items], resume=not args.no_resume,
        retry_errors=not args.no_retry_errors, shard=args.shard, dry_run=args.dry_run,
        code_files=list(spec.code_files) + [__file__],
    ) as writer:
        work = writer.pending(items, sample_indices_from_args(args))

        def infer(item: Item, sample_indices: List[int]) -> Dict[int, Prediction]:
            t0 = time.perf_counter()
            prepared = backend.prepare(item, cache.path(item), instruction(item, fmt))
            prep_share = (time.perf_counter() - t0) / max(1, len(sample_indices))
            out: Dict[int, Prediction] = {}
            for s in sample_indices:
                t1 = time.perf_counter()
                try:
                    chain = backend.chain(prepared, item, s)
                except Exception as exc:  # one failing chain must not void the item's other chains
                    writer.log_error(item["item_id"], s, format_traceback(exc))
                    backend.recover()
                    out[s] = Prediction(error=format_exception(exc), latency_s=time.perf_counter() - t1 + prep_share)
                    continue
                chain.latency_s = time.perf_counter() - t1 + prep_share
                out[s] = chain_to_prediction(chain, writer, item["item_id"], s, alt_threshold=args.alt_threshold)
            return out

        stats = run_loop(writer, work, infer, max_consecutive_errors=args.max_consecutive_errors)
    problems = [] if args.no_validate else validate_run(writer.run_dir)
    summary = {
        "run_dir": str(writer.run_dir), "model": spec.model, "dry_run": bool(args.dry_run),
        "items_selected": len(items), "items_run": stats.items, "records_written": stats.records,
        "errors": stats.errors, "n_items": writer.meta.get("n_items"), "problems": problems[:20],
    }
    print(json.dumps(summary, indent=2), file=sys.stdout)
    return 1 if problems else 0


# --------------------------------------------------------------------------- dry-run stubs

_STUB_TOKEN_RE = re.compile(r"\[SEG\]|<SEG>|\s+(?=\[SEG\]|<SEG>)|\s?[A-Za-z]+|\s?\d|\s?[^\sA-Za-z\d]|\s+")


class StubVocab:
    """Small deterministic vocabulary for synthetic chains; the seg token is one atomic token."""

    PAD, BOS, EOS, SEG = 0, 1, 2, 3

    def __init__(self, seg_token: str, eos_token: str = "</s>", size: int = 512) -> None:
        if size < 16:
            raise ValueError("vocabulary too small")
        self.seg_token, self.eos_token, self.size = seg_token, eos_token, int(size)
        self._strings: Dict[int, str] = {self.PAD: "<pad>", self.BOS: "<s>", self.EOS: eos_token, self.SEG: seg_token}

    def token_id(self, piece: str) -> int:
        if piece == self.seg_token:
            return self.SEG
        h = int.from_bytes(hashlib.sha1(piece.encode("utf-8")).digest()[:4], "little")
        tid = 4 + h % (self.size - 4)
        self._strings.setdefault(tid, piece)
        return tid

    def encode(self, text: str, add_eos: bool = True) -> Tuple[List[int], List[str]]:
        pieces = _STUB_TOKEN_RE.findall(text)
        if "".join(pieces) != text:
            raise ValueError(f"stub tokenizer cannot round-trip {text!r}")
        ids = [self.token_id(p) for p in pieces]
        if add_eos:
            ids.append(self.EOS)
            pieces = pieces + [self.eos_token]
        return ids, pieces

    def decode_one(self, tid: int) -> str:
        return self._strings.get(int(tid), f"<{int(tid)}>")


def stub_step_logits(rng: np.random.Generator, token_ids: Sequence[int], vocab: StubVocab,
                     seg_near_miss: bool = True) -> np.ndarray:
    """Synthetic raw logits ``(T, V)`` under which each ``token_ids[t]`` is the argmax.

    When the seg token is not among ``token_ids`` and ``seg_near_miss`` is set,
    one step gives it a logit just below the winner, so ``seg_token_prob``
    ("could have been emitted") is informative.
    """
    rows = rng.normal(0.0, 1.5, size=(len(token_ids), vocab.size)).astype(np.float64)
    for t, tid in enumerate(token_ids):
        rows[t, tid] = rows[t].max() + rng.gamma(2.0, 1.5)
    if seg_near_miss and vocab.SEG not in token_ids and len(token_ids):
        t = int(rng.integers(len(token_ids)))
        rows[t, vocab.SEG] = rows[t, token_ids[t]] - rng.uniform(0.2, 4.0)
    return rows


def stub_mask_logits(rng: np.random.Generator, mask: np.ndarray, fg: float = 3.0, bg: float = -4.0,
                     noise: float = 1.2) -> np.ndarray:
    """Synthetic pre-sigmoid logits from a boolean mask: ``fg``/``bg`` plus Gaussian noise."""
    m = to_bool_mask(mask)
    return (np.where(m, fg, bg) + rng.normal(0.0, noise, size=m.shape)).astype(np.float32)


def hf_revision_kwargs(model_path: str, repo: str, revision: str) -> Dict[str, str]:
    """``{"revision": revision}`` when ``model_path`` is the pinned HF repo id, else ``{}``.

    Pass the result to every ``from_pretrained`` (or hub download) of the
    checkpoint, so the commit that ``meta.json`` records is the one loaded. A
    local directory is recorded by its path and needs no revision.
    """
    return {"revision": revision} if model_path == repo else {}


def require_model_env(packages: Sequence[str], readme: str) -> None:
    """Exit with a clear message when a real run starts outside the model's environment."""
    import importlib.util

    missing = [p for p in packages if importlib.util.find_spec(p) is None]
    if missing:
        raise SystemExit(f"real runs need the model environment (missing: {', '.join(missing)}); see {readme} "
                         "or use --dry-run")


def check_image(image: Any, expected: int = 840) -> Tuple[int, int]:
    """Assert the U-MRG frame (square 840x840); returns (height, width)."""
    w, h = image.size
    if (w, h) != (expected, expected):
        raise ValueError(f"unexpected image size {w}x{h}; U-MRG test images are {expected}x{expected}")
    return h, w


def resize_longest_side_shape(h: int, w: int, target: int) -> Tuple[int, int]:
    """SAM ``ResizeLongestSide.get_preprocess_shape`` (segment_anything/utils/transforms.py)."""
    scale = target * 1.0 / max(h, w)
    return int(h * scale + 0.5), int(w * scale + 0.5)
