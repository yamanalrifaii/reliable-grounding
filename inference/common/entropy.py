"""Token-level uncertainty signals from top-k log-probabilities.

Inference engines return log-probs for only the k most likely tokens at each
generation step (vLLM's server caps ``top_logprobs`` at 20 by default), so the
entropy of the next-token distribution has to be estimated from a truncated
view. All values are in **nats** (natural log).

Notation at one step: ``p_1 >= ... >= p_m`` are the observed probabilities
(the top-k, plus the sampled token if the engine adds it when it falls outside
the top-k, so ``m`` is ``k`` or ``k + 1``); ``P = sum(p_i)`` is the observed
mass, ``r = max(0, 1 - P)`` the unobserved tail mass, and ``c`` the k-th
largest observed probability. Every unobserved token has probability at most
``c`` (otherwise it would be in the top-k).

Estimators (``estimator=``):

``"lower"`` (default)
    The smallest entropy of any full distribution consistent with what was
    observed: ``-sum p_i log p_i`` plus the least-entropy way to place the
    tail mass ``r`` in tokens of probability at most ``c``, i.e.
    ``floor(r / c)`` tokens of probability ``c`` and one with the remainder.
    It is exact when the top-k holds all the mass, never exceeds the true
    entropy, and keeps growing as the distribution flattens.
``"renorm"``
    Entropy of the top-k renormalised to sum to 1. Bounded by ``log m``; not
    a bound on the true entropy in either direction.
``"partial"``
    ``-sum p_i log p_i`` over the observed tokens only. A lower bound, but a
    loose one that *decreases* again for very flat distributions; included for
    comparison only.
``"upper"``
    ``-sum p_i log p_i - r log(r / (V - m))``: the tail spread uniformly over
    the ``V - m`` unobserved vocabulary entries. Needs ``vocab_size=V``.

``lower <= true entropy <= upper``. Record ``logprob_top_k`` and the estimator
in ``meta.json`` (``RunWriter(logprob_top_k=..., entropy_estimator=...)``).

What the engine's log-probs describe matters:

* vLLM 0.8.5 V1 returns log-probs of the **raw model distribution**, before
  temperature, top-k/top-p and repetition penalties. The entropy is therefore
  that of the untempered model, also for sampled chains.
* Hugging Face ``generate(output_scores=True)`` returns **processed** scores
  (after logits processors, and after temperature/top-k/top-p warpers when
  sampling). Under greedy decoding with no penalties these equal the raw
  logits. Use ``output_logits=True`` (transformers >= 4.38) for raw logits
  where available. With full logits, :meth:`TokenLogprobs.from_logits`
  also records the exact entropy.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ESTIMATORS: Tuple[str, ...] = ("lower", "renorm", "partial", "upper")
DEFAULT_ESTIMATOR = "lower"

_BRACKETS = re.compile(r"\[[^\[\]]*\]")
_DIGIT = re.compile(r"[0-9]")


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """``obj[name]`` for mappings, ``getattr(obj, name)`` otherwise."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_logprobs(values: Any) -> np.ndarray:
    """Float array of log-probs from a mapping (its values), floats, or ``Logprob``-like objects."""
    if isinstance(values, Mapping):
        values = list(values.values())
    out = []
    for v in values:
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            out.append(float(v))
        else:
            lp = _get(v, "logprob")
            if lp is None:
                raise TypeError(f"cannot read a log-prob from {v!r}")
            out.append(float(lp))
    return np.asarray(out, dtype=np.float64)


def _xlogx(p: np.ndarray) -> np.ndarray:
    """Elementwise ``-p log p`` with ``0 log 0 = 0``."""
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros_like(p)
    pos = p > 0
    out[pos] = -p[pos] * np.log(p[pos])
    return out


def entropy_from_topk(
    logprobs: Any,
    *,
    k: Optional[int] = None,
    estimator: str = DEFAULT_ESTIMATOR,
    vocab_size: Optional[int] = None,
) -> float:
    """Estimate one step's entropy (nats) from its observed log-probs.

    Args:
        logprobs: the observed log-probs: a mapping (token -> log-prob or
            ``Logprob``-like object with ``.logprob``, e.g. one entry of vLLM's
            ``CompletionOutput.logprobs``) or a sequence of floats/objects.
            ``-inf`` (or very negative) values count as probability 0.
        k: the requested top-k. Needed when the engine may append the sampled
            token outside the top-k (vLLM does), so the cap ``c`` is the k-th
            largest value rather than the smallest; otherwise ``"lower"`` may
            overshoot the true entropy at that step. ``None``: all observed
            values are taken to be the top set. :class:`TokenLogprobs` infers
            ``k`` when it is not given.
        estimator: one of :data:`ESTIMATORS` (see module docstring).
        vocab_size: vocabulary size, required for ``"upper"``.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}, got {estimator!r}")
    if k is not None and k < 1:
        raise ValueError("entropy needs top-k log-probs with k >= 1")
    lp = _as_logprobs(logprobs)
    if lp.size == 0:
        raise ValueError("no log-probs given")
    p = np.where(np.isfinite(lp), np.exp(np.minimum(lp, 0.0)), 0.0)
    head = float(_xlogx(p).sum())
    mass = float(p.sum())
    if estimator == "partial":
        return head
    if estimator == "renorm":
        if mass <= 0:
            return 0.0
        return float(_xlogx(p / mass).sum())
    tail = max(0.0, 1.0 - mass)
    if estimator == "upper":
        if vocab_size is None:
            raise ValueError("estimator='upper' needs vocab_size")
        n_unobserved = int(vocab_size) - int(p.size)
        if tail <= 0 or n_unobserved <= 0:
            return head
        return head - tail * math.log(tail / n_unobserved)
    # "lower": least-entropy completion of the tail with every token <= cap.
    if tail <= 0:
        return head
    ordered = np.sort(p)[::-1]
    idx = min(k, ordered.size) - 1 if k is not None else ordered.size - 1
    cap = float(ordered[idx])
    if cap <= 0:  # degenerate input; put the whole tail on one token
        return head + float(_xlogx(np.array([tail]))[0])
    n_full = math.floor(tail / cap + 1e-12)
    rem = max(0.0, tail - n_full * cap)
    return head + n_full * float(_xlogx(np.array([cap]))[0]) + float(_xlogx(np.array([rem]))[0])


def entropy_from_logits(logits: Any, axis: int = -1) -> np.ndarray:
    """Exact entropy (nats) of ``softmax(logits)`` along ``axis`` (float64, numerically stable)."""
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=axis, keepdims=True)
    logz = np.log(np.sum(np.exp(x), axis=axis, keepdims=True))
    logp = x - logz
    p = np.exp(logp)
    return -np.sum(np.where(p > 0, p * logp, 0.0), axis=axis)


def log_softmax(logits: Any, axis: int = -1) -> np.ndarray:
    """Numerically stable ``log_softmax`` in float64."""
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=axis, keepdims=True)
    return x - np.log(np.sum(np.exp(x), axis=axis, keepdims=True))


def span_token_indices(
    tokens: Sequence[str],
    start_marker: Optional[str] = None,
    end_marker: Optional[str] = None,
    *,
    char_pattern: Optional["re.Pattern[str]"] = None,
    within: Optional["re.Pattern[str]"] = None,
) -> List[int]:
    """Indices of tokens overlapping selected characters of ``"".join(tokens)``.

    The region is the text after the **last** ``start_marker`` up to the next
    ``end_marker`` (or the end). ``start_marker=None`` means the whole text;
    if ``start_marker`` is given but absent, the result is empty. Inside the
    region, characters are selected by ``within`` (spans matching that regex)
    and then ``char_pattern`` (single characters); both default to "all".

    Token strings must concatenate to the generated text (vLLM's
    ``decoded_token`` / OpenAI ``token`` do, up to multi-byte characters,
    which never affect ASCII digits and brackets).
    """
    text = "".join(tokens)
    if start_marker is None:
        lo, hi = 0, len(text)
    else:
        pos = text.rfind(start_marker)
        if pos < 0:
            return []
        lo = pos + len(start_marker)
        end = text.find(end_marker, lo) if end_marker else -1
        hi = end if end >= 0 else len(text)
    region = text[lo:hi]
    if within is not None:
        spans = [(lo + m.start(), lo + m.end()) for m in within.finditer(region)]
    else:
        spans = [(lo, hi)]
    selected = np.zeros(len(text), dtype=bool)
    for a, b in spans:
        if char_pattern is None:
            selected[a:b] = True
        else:
            for m in char_pattern.finditer(text, a, b):
                selected[m.start()] = True
    out, offset = [], 0
    for i, tok in enumerate(tokens):
        end = offset + len(tok)
        if end > offset and selected[offset:end].any():
            out.append(i)
        offset = end
    return out


def coordinate_token_indices(
    tokens: Sequence[str],
    start_marker: Optional[str] = "<answer>",
    end_marker: Optional[str] = "</answer>",
) -> List[int]:
    """Indices of tokens that carry digits of box/point coordinates.

    Coordinates are the digits inside ``[...]`` lists within the answer region
    (default: after the last ``<answer>``). Digits in JSON keys such as
    ``"points_1"`` are outside brackets and therefore excluded. Matches
    MedReasoner's ``{"bbox": [x1,y1,x2,y2], "points_1": [x,y], "points_2": [x,y]}``
    answer (``eval/utils.py`` ``extract_think_bbox_points`` @ 920fc2cf).
    """
    return span_token_indices(tokens, start_marker, end_marker, char_pattern=_DIGIT, within=_BRACKETS)


@dataclass
class TokenLogprobs:
    """Per-token log-probs of one generated sequence.

    Attributes:
        tokens: decoded token strings (concatenate to the generated text).
        logprobs: log-prob of each generated (chosen) token.
        top: per position, the observed log-probs (top-k plus the chosen token
            if it fell outside the top-k).
        k: requested top-k (``None``: every ``top`` entry is a top set).
        exact_entropy: full-vocabulary entropies when logits were available.
    """

    tokens: List[str]
    logprobs: List[float]
    top: List[List[float]]
    k: Optional[int] = None
    exact_entropy: Optional[List[float]] = field(default=None)

    def __post_init__(self) -> None:
        if not (len(self.tokens) == len(self.logprobs) == len(self.top)):
            raise ValueError("tokens, logprobs and top must have the same length")
        if self.exact_entropy is not None and len(self.exact_entropy) != len(self.tokens):
            raise ValueError("exact_entropy must have one value per token")

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def text(self) -> str:
        return "".join(self.tokens)

    # ------------------------------------------------------------- constructors

    @classmethod
    def from_openai(cls, content: Optional[Iterable[Any]], k: Optional[int] = None) -> "TokenLogprobs":
        """From an OpenAI-style ``choices[i].logprobs.content`` list (vLLM ``serve``).

        Each entry has ``token``, ``logprob`` and ``top_logprobs`` (list of
        ``{token, logprob}``); dicts and pydantic objects both work. The chosen
        token is added to the observed set when it is not among the top entries.
        """
        tokens, chosen, top = [], [], []
        n_top = []
        for entry in content or []:
            tok = str(_get(entry, "token", ""))
            lp = float(_get(entry, "logprob"))
            observed, found = [], False
            alts = _get(entry, "top_logprobs", None) or []
            n_top.append(len(alts))
            for alt in alts:
                alp = float(_get(alt, "logprob"))
                observed.append(alp)
                if not found and str(_get(alt, "token", "")) == tok and math.isclose(alp, lp, rel_tol=1e-6, abs_tol=1e-6):
                    found = True
            if not found:
                observed.append(lp)
            tokens.append(tok)
            chosen.append(lp)
            top.append(observed)
        if k is None and n_top and max(n_top) > 0:
            k = max(n_top)  # OpenAI format returns exactly top_logprobs entries per step
        return cls(tokens, chosen, top, k=k)

    @classmethod
    def from_vllm(
        cls,
        logprobs: Optional[Sequence[Mapping[int, Any]]],
        token_ids: Sequence[int],
        k: Optional[int] = None,
        decode: Optional[Callable[[int], str]] = None,
    ) -> "TokenLogprobs":
        """From vLLM offline ``CompletionOutput.logprobs`` and ``.token_ids``.

        ``logprobs[t]`` maps token id -> ``Logprob`` (``.logprob``,
        ``.decoded_token``) or a float, and contains the sampled token. Token
        strings come from ``decoded_token``, else ``decode(token_id)``, else
        ``str(token_id)``.
        """
        if logprobs is None:
            raise ValueError("no log-probs: request them with SamplingParams(logprobs=k)")
        if len(logprobs) != len(token_ids):
            raise ValueError(f"{len(logprobs)} log-prob steps for {len(token_ids)} tokens")
        tokens, chosen, top = [], [], []
        for step, tid in zip(logprobs, token_ids):
            entry = step.get(tid) if isinstance(step, Mapping) else None
            if entry is None:
                raise ValueError(f"sampled token {tid} missing from its log-prob step")
            lp = float(entry) if isinstance(entry, (int, float)) else float(_get(entry, "logprob"))
            tok = None if isinstance(entry, (int, float)) else _get(entry, "decoded_token")
            if tok is None:
                tok = decode(tid) if decode is not None else str(tid)
            tokens.append(str(tok))
            chosen.append(lp)
            top.append(_as_logprobs(step).tolist())
        if k is None and top:
            # Each step holds k entries, or k + 1 when the sampled token is outside
            # the top-k, so the shortest step reveals k. Pass k explicitly if known.
            k = min(len(t) for t in top)
        return cls(tokens, chosen, top, k=k)

    @classmethod
    def from_logits(
        cls,
        logits: Iterable[Any],
        token_ids: Sequence[int],
        k: int = 20,
        decode: Optional[Callable[[int], str]] = None,
    ) -> "TokenLogprobs":
        """From per-step logits (``(T, V)`` array or an iterable of ``(V,)`` rows).

        Keeps the top-``k`` (plus the chosen token) for the truncated
        estimators, and the exact full-vocabulary entropy in ``exact_entropy``.
        Convert torch tensors with ``.float().cpu().numpy()`` first.
        """
        tokens, chosen, top, exact = [], [], [], []
        n = 0
        for row, tid in zip(logits, token_ids):
            n += 1
            lp = log_softmax(np.asarray(row, dtype=np.float64).reshape(-1))
            kk = min(k, lp.size)
            idx = np.argpartition(-lp, kk - 1)[:kk]
            observed = lp[idx].tolist()
            if int(tid) not in set(idx.tolist()):
                observed.append(float(lp[int(tid)]))
            p = np.exp(lp)
            exact.append(float(-np.sum(np.where(p > 0, p * lp, 0.0))))
            tokens.append(decode(int(tid)) if decode is not None else str(int(tid)))
            chosen.append(float(lp[int(tid)]))
            top.append(observed)
        if n != len(token_ids):
            raise ValueError(f"{n} logit rows for {len(token_ids)} tokens")
        return cls(tokens, chosen, top, k=k, exact_entropy=exact)

    # ------------------------------------------------------------- signals

    def slice(self, start: Optional[int] = None, stop: Optional[int] = None) -> "TokenLogprobs":
        """Sub-sequence (e.g. drop a trailing EOS or keep only the answer)."""
        sl = slice(start, stop)
        exact = None if self.exact_entropy is None else self.exact_entropy[sl]
        return TokenLogprobs(self.tokens[sl], self.logprobs[sl], self.top[sl], self.k, exact)

    def entropies(self, estimator: str = DEFAULT_ESTIMATOR, vocab_size: Optional[int] = None) -> np.ndarray:
        """Per-token entropy estimates (nats); ``estimator="exact"`` uses ``exact_entropy``."""
        if estimator == "exact":
            if self.exact_entropy is None:
                raise ValueError("exact entropies need full logits (from_logits)")
            return np.asarray(self.exact_entropy, dtype=np.float64)
        return np.asarray(
            [entropy_from_topk(t, k=self.k, estimator=estimator, vocab_size=vocab_size) for t in self.top],
            dtype=np.float64,
        )

    def mean_entropy(
        self,
        indices: Optional[Sequence[int]] = None,
        estimator: str = DEFAULT_ESTIMATOR,
        vocab_size: Optional[int] = None,
    ) -> Optional[float]:
        """Mean entropy over ``indices`` (default: all tokens); ``None`` if empty."""
        ent = self.entropies(estimator, vocab_size)
        if indices is not None:
            ent = ent[np.asarray(list(indices), dtype=int)] if len(indices) else ent[:0]
        return float(ent.mean()) if ent.size else None

    def seq_logprob(self) -> Optional[float]:
        """Sum of the chosen tokens' log-probs; ``None`` for an empty sequence."""
        return float(np.sum(self.logprobs)) if self.logprobs else None

    def coordinate_indices(
        self, start_marker: Optional[str] = "<answer>", end_marker: Optional[str] = "</answer>"
    ) -> List[int]:
        """See :func:`coordinate_token_indices`."""
        return coordinate_token_indices(self.tokens, start_marker, end_marker)

    def signals(
        self,
        estimator: str = DEFAULT_ESTIMATOR,
        vocab_size: Optional[int] = None,
        coord_markers: Optional[Tuple[Optional[str], Optional[str]]] = ("<answer>", "</answer>"),
    ) -> Dict[str, Optional[float]]:
        """``seq_logprob``, ``mean_token_entropy`` and ``coord_token_entropy`` for ``signals``.

        ``coord_markers=None`` skips the coordinate signal (models without
        coordinate output); it is ``None`` when no coordinate digits are found.
        """
        ent = self.entropies(estimator, vocab_size)
        coord = None
        if coord_markers is not None:
            idx = self.coordinate_indices(*coord_markers)
            if idx:
                coord = float(ent[np.asarray(idx, dtype=int)].mean())
        return {
            "seq_logprob": self.seq_logprob(),
            "mean_token_entropy": float(ent.mean()) if ent.size else None,
            "coord_token_entropy": coord,
        }
