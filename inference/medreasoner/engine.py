"""Reasoner engines: vLLM 0.8.5 offline generation for MedReasoner, and a dry-run stub.

Decoding (what upstream does and what this adapter does):

* **Upstream greedy.** ``eval/eval.py`` L111 calls HF ``generate(...,
  max_new_tokens=2048, do_sample=False)``; the checkpoint's
  ``generation_config.json`` (zzzyzh/MedReasoner-Soft-7B @ 14c68998) still
  contributes ``repetition_penalty=1.05`` (a logits processor, applied under
  greedy search) and ``eos_token_id=[151645, 151643]``. ``vllm_eval.py`` sends
  no sampling parameters, so vLLM applies the same generation config
  (``temperature 0.1, top_k 1, top_p 0.001``: effectively greedy).
* **sample_idx 0** here: vLLM ``temperature=0`` (greedy), ``repetition_penalty
  1.05``, ``max_tokens 2048``. EOS ids come from the generation config in
  both vLLM modes (``SamplingParams.update_from_generation_config``,
  vllm v0.8.5 ``sampling_params.py`` L460-L484).
* **sample_idx 1..K**: an explicit ``SamplingParams`` (``top_k=-1``, CLI
  ``temperature``/``top_p``, ``repetition_penalty`` 1.05, ``logprobs=20``,
  ``n=K``, a per-item ``seed``). Offline ``LLM.generate`` with explicit params
  never merges the model's generation config into them
  (``entrypoints/llm.py`` L272-L278 only builds defaults when none are
  given), so the released ``top_k=1, top_p=0.001`` cannot collapse the K
  chains. With a seed, vLLM V1 gives child ``i`` of an ``n=K`` request the
  seed ``seed + i`` (``v1/engine/parallel_sampling.py`` L46-L74), so chain
  ``j`` (sample_idx ``j``, child ``j-1``) equals an ``n=1`` request with seed
  ``seed + j - 1``. :func:`plan_requests` uses one ``n=K`` request when all K
  chains are pending and per-chain ``n=1`` requests on resume, so a resumed
  chain is the same draw (up to batch-dependent GPU numerics).
* **Log-probs**: ``logprobs=20`` on every request. vLLM 0.8.5 (V1) returns
  log-probs of the raw model distribution (before temperature, top-k/top-p
  and repetition penalty). Its ``Logprob.decoded_token`` is the byte-level
  BPE string (``convert_ids_to_tokens``; ``transformers_utils/
  detokenizer_utils.py`` L77-L93), so token strings are re-decoded here with
  the tokenizer (one id at a time) for the span search.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from inference.common.entropy import TokenLogprobs

from . import prompt as P

log = logging.getLogger(__name__)

#: Released checkpoints (HF model API ``sha``, 2026-11-04).
CHECKPOINTS: Dict[str, Tuple[str, str]] = {
    "soft": ("zzzyzh/MedReasoner-Soft-7B", "14c68998667e0336643bfbca8a15f9bbbdb81423"),
    "hard": ("zzzyzh/MedReasoner-Hard-7B", "1e53d235a0213d1e0ce668ae95f52e4521fdda4f"),
}


@dataclass
class SamplingConfig:
    """Decoding settings for greedy (sample_idx 0) and sampled (1..K) chains."""

    K: int = 8
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    repetition_penalty: float = 1.05
    max_tokens: int = 2048
    logprobs: int = 20
    sampling_seed: int = 0

    def __post_init__(self) -> None:
        if self.K < 0:
            raise ValueError("K must be >= 0")
        if self.temperature <= 0 and self.K > 0:
            raise ValueError("sampled chains need temperature > 0")
        if not (0 < self.top_p <= 1):
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k == 0 or self.top_k < -1:
            raise ValueError("top_k must be -1 (disabled) or >= 1")
        if self.logprobs < 1:
            raise ValueError("logprobs must be >= 1 (entropy signals need them)")


@dataclass
class ChainRequest:
    """One engine request. ``sample_indices[i]`` receives completion ``i`` (``CompletionOutput.index``)."""

    item_id: str
    sample_indices: List[int]
    greedy: bool
    seed: Optional[int]

    @property
    def n(self) -> int:
        return len(self.sample_indices)


@dataclass
class ChainOutput:
    """One generated chain."""

    text: str
    token_ids: List[int]
    token_strs: List[str]
    logprobs: Optional[Sequence[Mapping[int, Any]]]
    finish_reason: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def token_logprobs(self, k: int) -> Optional[TokenLogprobs]:
        """Per-token log-probs with tokenizer-decoded token strings (``None`` without log-probs)."""
        if self.logprobs is None or not self.token_ids:
            return None
        tl = TokenLogprobs.from_vllm(self.logprobs, self.token_ids, k=k)
        if len(self.token_strs) != len(tl.tokens):
            raise ValueError(f"{len(self.token_strs)} token strings for {len(tl.tokens)} log-prob steps")
        return TokenLogprobs(list(self.token_strs), tl.logprobs, tl.top, k=tl.k)


def item_seed(base_seed: int, item_id: str, K: int) -> int:
    """Deterministic per-item seed; chain j uses ``item_seed + j - 1``.

    With the default ``base_seed=0`` this is exactly plan §5:
    ``int(sha256(item_id)[:8], 16)`` (first 8 hex digits, so < 2**32). A non-zero
    ``base_seed`` (a non-confirmatory re-draw) hashes ``"{base_seed}|{item_id}"`` the same
    way. ``K`` is kept for call compatibility; vLLM seeds are Python ints passed to
    ``torch.Generator.manual_seed``, so ``seed + K`` needs no 31-bit bound.
    """
    key = item_id if int(base_seed) == 0 else f"{int(base_seed)}|{item_id}"
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def plan_requests(item_id: str, pending: Sequence[int], cfg: SamplingConfig) -> List[ChainRequest]:
    """Engine requests for the pending sample indices of one item (see module docstring)."""
    pending = sorted(set(int(s) for s in pending))
    bad = [s for s in pending if s < 0 or s > cfg.K]
    if bad:
        raise ValueError(f"sample indices {bad} outside 0..K={cfg.K}")
    reqs: List[ChainRequest] = []
    if 0 in pending:
        reqs.append(ChainRequest(item_id, [0], greedy=True, seed=None))
    sampled = [s for s in pending if s > 0]
    if sampled:
        base = item_seed(cfg.sampling_seed, item_id, cfg.K)
        if sampled == list(range(1, cfg.K + 1)):
            reqs.append(ChainRequest(item_id, sampled, greedy=False, seed=base))
        else:
            reqs.extend(ChainRequest(item_id, [s], greedy=False, seed=base + s - 1) for s in sampled)
    return reqs


# --------------------------------------------------------------------------- vLLM


class VllmReasoner:
    """MedReasoner on vLLM 0.8.5 (offline ``LLM.generate``). Heavy imports happen in ``__init__``."""

    def __init__(
        self,
        model: str,
        revision: Optional[str],
        cfg: SamplingConfig,
        *,
        prompt_variant: str = "eval",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.80,
        max_model_len: int = 8192,
        enforce_eager: bool = False,
        engine_seed: int = 0,
    ) -> None:
        from transformers import AutoProcessor
        from vllm import LLM

        self.cfg, self.prompt_variant = cfg, prompt_variant
        self.llm = LLM(
            model=model,
            revision=revision,
            tokenizer_revision=revision,
            dtype="bfloat16",  # eval/eval.py L32 (config.json says float32; weights are bf16)
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            limit_mm_per_prompt={"image": 1},
            max_logprobs=max(20, cfg.logprobs),
            seed=engine_seed,
            enforce_eager=enforce_eager,
        )
        self.tokenizer = self.llm.get_tokenizer()
        # eval/eval.py L36: AutoProcessor.from_pretrained(model_path, padding_side="left")
        self.processor = AutoProcessor.from_pretrained(model, revision=revision, padding_side="left")
        ip = self.processor.image_processor
        self.vision_hw = P.check_frame_preserved(
            840, 840, min_pixels=getattr(ip, "min_pixels", None), max_pixels=getattr(ip, "max_pixels", None),
            patch_size=int(getattr(ip, "patch_size", 14)), merge_size=int(getattr(ip, "merge_size", 2)),
        )
        self._template_checked = False

    def build_prompt(self, question: str, image: Any) -> str:
        messages = P.build_messages(question, image, self.prompt_variant)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if not self._template_checked:
            self._template_checked = True
            local = P.render_chat(messages)
            if text != local:
                log.warning("HF chat template output differs from the local rendering; using HF's (upstream).")
        return text

    def _params(self, req: ChainRequest) -> Any:
        from vllm import SamplingParams

        c = self.cfg
        common = dict(
            n=req.n, repetition_penalty=c.repetition_penalty, presence_penalty=0.0, frequency_penalty=0.0,
            min_p=0.0, max_tokens=c.max_tokens, logprobs=c.logprobs, seed=req.seed, skip_special_tokens=True,
        )
        if req.greedy:
            return SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, **common)
        return SamplingParams(temperature=c.temperature, top_p=c.top_p, top_k=c.top_k, **common)

    def generate(self, batch: Sequence[Tuple[Dict[str, Any], str, Any, ChainRequest]]) -> List[List[ChainOutput]]:
        """``batch``: ``(item, prompt_text, pil_image, request)``; returns one chain list per request."""
        if not batch:
            return []
        inputs = [{"prompt": text, "multi_modal_data": {"image": image}} for _, text, image, _ in batch]
        params = [self._params(req) for *_, req in batch]
        outs = self.llm.generate(inputs, params, use_tqdm=False)
        result: List[List[ChainOutput]] = []
        for out, (_, _, _, req) in zip(outs, batch):
            comps = sorted(out.outputs, key=lambda c: c.index)
            if len(comps) != req.n:
                raise RuntimeError(f"{req.item_id}: expected {req.n} completions, got {len(comps)}")
            chains = []
            for c in comps:
                ids = [int(t) for t in c.token_ids]
                strs = self.tokenizer.batch_decode([[t] for t in ids], skip_special_tokens=False) if ids else []
                chains.append(ChainOutput(
                    text=c.text, token_ids=ids, token_strs=list(strs), logprobs=c.logprobs,
                    finish_reason=c.finish_reason,
                    extra={"stop_reason": c.stop_reason if isinstance(c.stop_reason, (int, str)) else None},
                ))
            result.append(chains)
        return result


# --------------------------------------------------------------------------- dry run


def _stub_text(rng: Any, item: Dict[str, Any], box: Any, points: Any, emitted: bool) -> str:
    """Synthetic output in the released models' style (single-quoted JSON in ``<answer>``).

    Also injects the failure shapes the parser must handle: a missing point
    (rejected like upstream) and an inverted box (accepted like upstream).
    """
    think = (f"<think> The question implies the {str(item.get('category', 'target')).replace('_', ' ')}; "
             "it is identified by its shape, position and intensity. </think>")
    if not emitted:
        return think
    u = rng.random()
    if u < 0.04:
        return f"{think}\n<answer>{{'bbox': {list(box)}, 'points_1': {list(points[0])}}}</answer>"
    if u < 0.08:
        box = [box[2], box[1], box[0], box[3]]
    return (f"{think}\n<answer>{{'bbox': [{box[0]}, {box[1]}, {box[2]}, {box[3]}], "
            f"'points_1': [{points[0][0]}, {points[0][1]}], 'points_2': [{points[1][0]}, {points[1][1]}]}}</answer>")


class StubReasoner:
    """Dry-run stand-in for :class:`VllmReasoner` (no model; deterministic per item and sample)."""

    def __init__(self, stub: Any, cfg: SamplingConfig, prompt_variant: str = "eval") -> None:
        self.stub, self.cfg, self.prompt_variant = stub, cfg, prompt_variant
        self.vision_hw = P.check_frame_preserved(840, 840, min_pixels=3136, max_pixels=12845056)

    def build_prompt(self, question: str, image: Any) -> str:
        return P.render_chat(P.build_messages(question, image, self.prompt_variant))

    def generate(self, batch: Sequence[Tuple[Dict[str, Any], str, Any, ChainRequest]]) -> List[List[ChainOutput]]:
        result = []
        for item, text, image, req in batch:
            if "<|image_pad|>" not in text or image is None:
                raise ValueError("prompt has no image placeholder or no image")
            chains = []
            for s in req.sample_indices:
                gen = self.stub.generate(item, s, prompt=text, image=image)
                steps, ids = gen.vllm_logprobs()
                chains.append(ChainOutput(
                    text=gen.text, token_ids=list(ids), token_strs=list(gen.token_logprobs.tokens),
                    logprobs=steps, finish_reason="stop",
                ))
            result.append(chains)
        return result
