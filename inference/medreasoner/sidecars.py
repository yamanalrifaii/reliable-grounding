"""Side files of a MedReasoner run that PACE and SDC need (plan §6.1, §8.1 item 2, §11.1).

Two kinds, both referenced from a record's ``signals`` by a path relative to
the run directory (``<item_id_safe>`` as for masks, ``schema/predictions.md``):

``coord_tokens/<item_id_safe>__<sample_idx>.json`` (``x_coord_tokens_path``)
    One file per chain that returned log-probs, every sample. For each
    generated token that carries a coordinate digit inside the first
    ``<answer>{...}</answer>`` (the tokens behind ``coord_token_entropy``), in
    output order: the token string, its id, its log-prob and vocabulary rank,
    the engine's top-k ids and log-probs (k = ``logprob_top_k``, 20), the
    entropy estimate (``"lower"`` by default, nats, the same values
    ``coord_token_entropy`` averages) and, per digit it carries, the
    coordinate (:data:`.parse.COORD_NAMES` index) and place value. Format
    :data:`COORD_TOKENS_FORMAT`; see :func:`build_coord_tokens`.

``mask_logits/<item_id_safe>__0.npy`` (``x_mask_logits_path``)
    Sample 0 only, when MedSAM2 ran: the low-resolution logits of the kept
    joint-prompt (points + box) mask, i.e. ``low_res_masks[best]`` from
    ``SAM2ImagePredictor.predict`` (MedReasoner ``sam_zoo/sam2/
    sam2_image_predictor.py`` @ 920fc2c, L302-L303 and L431-L434): float32,
    shape ``(image_size // 4, image_size // 4)`` = (256, 256) for the
    1024-pixel config, clamped to [-32, 32] by the predictor. The 840x840 hard
    mask is ``F.interpolate(unclamped, (840, 840), bilinear,
    align_corners=False) > 0``; re-upsampling the saved (clamped) array with
    :func:`inference.common.masks.upsample_logits` reproduces it except, at
    most, at boundary pixels next to a low-res logit beyond +-32
    (:func:`logits_mask_dice` measures the agreement).

Token log-probs come from vLLM 0.8.5 offline ``CompletionOutput.logprobs``
(``vllm/outputs.py``): one ``dict[token_id, Logprob]`` per generated token,
``Logprob(logprob, rank, decoded_token)`` (``vllm/sequence.py`` L37-L48 @ v0.8.5).
V1 builds each dict with the sampled token first, then the top-k by rank
(``vllm/v1/engine/logprobs.py`` ``_make_logprob_dict``), from the raw model
log-softmax before temperature, penalties and top-k/top-p
(``vllm/v1/sample/sampler.py`` L28-L36, ``gather_logprobs`` L136-L180), so a step holds
k entries, or k + 1 when the sampled token is not in the top-k.
``decoded_token`` is the byte-level BPE piece, so the token strings here are
the adapter's per-id tokenizer decodes (``engine.VllmReasoner.generate``). In
the Qwen2.5 tokenizer of both checkpoints every ASCII digit is a token of its
own (the pre-tokenizer splits ``\\p{N}`` one character at a time, and no
vocabulary entry holds a digit with any other character; ids 15-24 are
``0``-``9``), so each coordinate digit is exactly one token.
"""

from __future__ import annotations

import io
import json
import math
import os
import tempfile
from bisect import bisect_right
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from inference.common.masks import read_mask_png, upsample_logits
from inference.common.paths import FRAME_SIZE

from .parse import ANSWER_RE, COORD_NAMES, ParsedAnswer, answer_numbers, answer_token_spans, coordinates_match

#: Format tag of the per-chain coordinate-token files.
COORD_TOKENS_FORMAT = "rg-coord-tokens/1"
COORD_TOKENS_SUBDIR = "coord_tokens"
MASK_LOGITS_SUBDIR = "mask_logits"
#: ``SAM2ImagePredictor._predict`` clamps the returned low-res logits to this range (L434).
SAM2_LOGIT_CLAMP = 32.0

_PAYLOAD_KEYS = ("format", "item_id", "sample_idx", "logprob_top_k", "entropy_estimator", "n_tokens",
                 "answer_found", "parse_ok", "coords_match_parsed", "coords", "tokens")
_TOKEN_KEYS = ("pos", "token_id", "token", "logprob", "rank", "top_token_ids", "top_logprobs", "entropy", "digits")


def _finite(x: Any) -> Optional[float]:
    """``float(x)``, or ``None`` when it is not finite (strict JSON has no NaN/Infinity)."""
    v = float(x)
    return v if math.isfinite(v) else None


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` via a temporary file in the same directory and ``os.replace``."""
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=path.suffix, dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- coordinate tokens


def step_entries(step: Mapping[int, Any], chosen_id: int, k: int) -> Tuple[float, Optional[int], List[int], List[float]]:
    """``(chosen log-prob, chosen rank, top-k ids, top-k log-probs)`` of one vLLM log-prob step.

    ``step`` maps token id -> ``Logprob`` (or a bare float). With k + 1
    entries the sampled token is the extra one and is left out of the top-k.
    The top-k is ordered by log-prob (ties by rank), most likely first.
    """
    entries: List[Tuple[int, float, Optional[int]]] = []
    for tid, v in step.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            entries.append((int(tid), float(v), None))
        else:
            rank = getattr(v, "rank", None)
            entries.append((int(tid), float(getattr(v, "logprob")), None if rank is None else int(rank)))
    chosen = [e for e in entries if e[0] == int(chosen_id)]
    if not chosen:
        raise ValueError(f"sampled token {chosen_id} missing from its log-prob step")
    top = [e for e in entries if e[0] != int(chosen_id)] if len(entries) > k else entries
    top.sort(key=lambda e: (-e[1], e[2] if e[2] is not None else 0))
    top = top[:k]
    return chosen[0][1], chosen[0][2], [e[0] for e in top], [e[1] for e in top]


def _token_of_char(tokens: Sequence[str]) -> Tuple[List[int], List[int]]:
    """``(ends, idx)``: token ``idx[j]`` covers characters up to ``ends[j]`` (zero-length tokens skipped)."""
    ends, idx, offset = [], [], 0
    for i, tok in enumerate(tokens):
        if tok:
            offset += len(tok)
            ends.append(offset)
            idx.append(i)
    return ends, idx


def build_coord_tokens(
    *,
    item_id: str,
    sample_idx: int,
    tokens: Sequence[str],
    token_ids: Sequence[int],
    steps: Sequence[Mapping[int, Any]],
    entropies: Sequence[float],
    k: int,
    estimator: str,
    parsed: ParsedAnswer,
) -> Dict[str, Any]:
    """The coordinate-token record of one chain (format :data:`COORD_TOKENS_FORMAT`).

    Args:
        tokens: per-token strings whose concatenation is searched (the
            adapter's tokenizer decodes), one per generated token.
        token_ids, steps: ``CompletionOutput.token_ids`` and ``.logprobs``.
        entropies: per-token entropy estimates (``TokenLogprobs.entropies``).
        k: requested top-k (``SamplingParams.logprobs``).
        parsed: :func:`.parse.parse_answer` of the chain's text.

    Fields: ``format``, ``item_id``, ``sample_idx``, ``logprob_top_k``,
    ``entropy_estimator``, ``n_tokens`` (all generated tokens incl. EOS, =
    ``signals.x_n_tokens``), ``answer_found`` (an ``<answer>{...}</answer>``
    is present), ``parse_ok`` (= ``signals.x_parse_ok``),
    ``coords_match_parsed`` (the 8 mapped numbers equal the parsed raw box and
    points; null when parsing failed; when false, no digit is mapped),
    ``coords`` (mapped numbers: ``coord``, ``name``, ``text``, ``value``;
    ``value`` is null when ``text`` is not a finite float, e.g. ``1e999`` or a
    309-digit integer, which only occurs in answers that failed to parse), and
    ``tokens``: one entry per coordinate-digit token in output order with
    ``pos`` (index among generated tokens), ``token_id``, ``token``,
    ``logprob``, ``rank`` (vocabulary rank, 1 = most likely; null if the
    engine gave none), ``top_token_ids`` / ``top_logprobs`` (top-k, most
    likely first; the sampled token is among them unless its rank > k),
    ``entropy`` and ``digits`` (``[{"coord": 0-7 or null, "place": p}]`` per
    digit character, in text order; the digit stands for ``10**place``;
    ``place`` is null for exponent digits).
    """
    n = len(token_ids)
    if not (len(tokens) == len(steps) == len(entropies) == n):
        raise ValueError(f"tokens/steps/entropies/token_ids differ in length: "
                         f"{len(tokens)}/{len(steps)}/{len(entropies)}/{n}")
    joined = "".join(tokens)
    coord_idx, _ = answer_token_spans(tokens)
    numbers = answer_numbers(joined)
    match = coordinates_match(numbers, parsed)
    ends, idx = _token_of_char(tokens)
    digits: Dict[int, List[Dict[str, Optional[int]]]] = {}
    for num in numbers:
        coord = num.coord if match is not False else None
        for offset, place in num.digits:
            t = idx[bisect_right(ends, offset)]
            digits.setdefault(t, []).append({"coord": coord, "place": place})
    out_tokens = []
    for i in coord_idx:
        lp, rank, top_ids, top_lps = step_entries(steps[i], int(token_ids[i]), k)
        out_tokens.append({
            "pos": int(i), "token_id": int(token_ids[i]), "token": str(tokens[i]), "logprob": _finite(lp),
            "rank": rank, "top_token_ids": top_ids, "top_logprobs": [_finite(v) for v in top_lps],
            "entropy": _finite(entropies[i]), "digits": digits.get(i, []),
        })
    coords = sorted(({"coord": num.coord, "name": COORD_NAMES[num.coord], "text": num.text,
                      "value": _finite(num.value)}  # 1e999 / 309+ digits: null (strict JSON); parse failed then
                     for num in numbers if num.coord is not None and match is not False), key=lambda c: c["coord"])
    return {
        "format": COORD_TOKENS_FORMAT, "item_id": item_id, "sample_idx": int(sample_idx), "logprob_top_k": int(k),
        "entropy_estimator": estimator, "n_tokens": n, "answer_found": ANSWER_RE.search(joined) is not None,
        "parse_ok": bool(parsed.ok), "coords_match_parsed": match, "coords": coords, "tokens": out_tokens,
    }


def write_coord_tokens(writer: Any, item_id: str, sample_idx: int, payload: Mapping[str, Any]) -> str:
    """Write ``payload`` to ``coord_tokens/<item_id_safe>__<sample_idx>.json`` atomically; returns the relative path."""
    path, rel = writer.aux_path(item_id, sample_idx, COORD_TOKENS_SUBDIR, ".json")
    atomic_write_bytes(path, json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8"))
    return rel


def read_coord_tokens(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a coordinate-token file."""
    with open(os.fspath(path), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_coord_tokens(payload: Mapping[str, Any]) -> List[str]:
    """Structural checks of one coordinate-token record; returns problems (empty = valid)."""
    probs: List[str] = []
    if not isinstance(payload, Mapping):
        return ["not a JSON object"]
    missing = [key for key in _PAYLOAD_KEYS if key not in payload]
    if missing:
        return [f"missing keys {missing}"]
    if payload["format"] != COORD_TOKENS_FORMAT:
        probs.append(f"format {payload['format']!r} != {COORD_TOKENS_FORMAT!r}")
    k, n = payload["logprob_top_k"], payload["n_tokens"]
    if not (_is_int(k) and k >= 1) or not (_is_int(n) and n >= 0):
        return probs + ["logprob_top_k / n_tokens must be integers"]
    if payload["coords_match_parsed"] not in (None, True, False):
        probs.append("coords_match_parsed must be true, false or null")
    for c in payload["coords"]:
        if not (_is_int(c.get("coord")) and 0 <= c["coord"] < len(COORD_NAMES)) or c.get("name") != COORD_NAMES[c["coord"]]:
            probs.append(f"bad coord entry {c!r}"[:200])
        elif not (c.get("value") is None or _is_num(c["value"])) or (payload["parse_ok"] and c.get("value") is None):
            probs.append(f"coord value must be a finite number (null allowed only when parse_ok is false): {c!r}"[:200])
    last = -1
    for t in payload["tokens"]:
        where = f"token at pos {t.get('pos')!r}"
        if [key for key in _TOKEN_KEYS if key not in t]:
            probs.append(f"{where}: missing keys")
            continue
        if not (_is_int(t["pos"]) and last < t["pos"] < n):
            probs.append(f"{where}: positions must increase within 0..n_tokens-1")
        else:
            last = t["pos"]
        if not isinstance(t["token"], str) or not _is_int(t["token_id"]):
            probs.append(f"{where}: token / token_id types")
        if t["rank"] is not None and not (_is_int(t["rank"]) and t["rank"] >= 1):
            probs.append(f"{where}: rank must be a positive integer or null")
        ids, lps = t["top_token_ids"], t["top_logprobs"]
        if not (isinstance(ids, list) and isinstance(lps, list) and len(ids) == len(lps) and 1 <= len(lps) <= k):
            probs.append(f"{where}: top_token_ids/top_logprobs must be equal-length lists of 1..k entries")
        elif not all(_is_num(v) and v <= 1e-6 for v in lps) or any(a < b for a, b in zip(lps, lps[1:])):
            probs.append(f"{where}: top_logprobs must be finite, <= 0 and non-increasing")
        if not (_is_num(t["logprob"]) and t["logprob"] <= 1e-6):
            probs.append(f"{where}: logprob must be finite and <= 0")
        if not (_is_num(t["entropy"]) and t["entropy"] >= 0):
            probs.append(f"{where}: entropy must be finite and >= 0")
        if not t["digits"] or not all((d.get("coord") is None or (_is_int(d["coord"]) and 0 <= d["coord"] < len(COORD_NAMES)))
                                      and (d.get("place") is None or _is_int(d["place"])) for d in t["digits"]):
            probs.append(f"{where}: digits must be a non-empty list of {{coord, place}}")
    return probs


# --------------------------------------------------------------------------- mask logits


def kept_low_res_logits(low_res_logits: Optional[np.ndarray], kept_index: int) -> Optional[np.ndarray]:
    """``low_res_logits[kept_index]`` as a 2-D float32 array (``None`` when the predictor gave none)."""
    if low_res_logits is None:
        return None
    arr = np.asarray(low_res_logits)
    if arr.ndim != 3:
        raise ValueError(f"low-res logits must be (C, h, w), got shape {arr.shape}")
    return np.ascontiguousarray(arr[int(kept_index)], dtype=np.float32)


def write_mask_logits(writer: Any, item_id: str, sample_idx: int, logits: np.ndarray) -> str:
    """Save a 2-D float32 logit map to ``mask_logits/<item_id_safe>__<sample_idx>.npy``; returns the relative path."""
    arr = np.asarray(logits)
    if arr.ndim != 2 or arr.dtype != np.float32:
        raise ValueError(f"mask logits must be a 2-D float32 array, got {arr.dtype} {arr.shape}")
    path, rel = writer.aux_path(item_id, sample_idx, MASK_LOGITS_SUBDIR, ".npy")
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    atomic_write_bytes(path, buf.getvalue())
    return rel


def read_mask_logits(path: Union[str, Path]) -> np.ndarray:
    """Load a saved logit map (float32, (h, w))."""
    return np.load(os.fspath(path), allow_pickle=False)


def validate_mask_logits(arr: np.ndarray, shape: Optional[Tuple[int, int]] = None) -> List[str]:
    """Checks of one saved logit map: 2-D float32, finite, within the predictor's +-32 clamp."""
    probs: List[str] = []
    if arr.ndim != 2 or arr.dtype != np.float32:
        return [f"expected a 2-D float32 array, got {arr.dtype} {arr.shape}"]
    if shape is not None and tuple(arr.shape) != tuple(shape):
        probs.append(f"shape {arr.shape} != {tuple(shape)}")
    if not np.isfinite(arr).all():
        probs.append("non-finite values")
    elif float(np.abs(arr).max(initial=0.0)) > SAM2_LOGIT_CLAMP:
        probs.append(f"values outside [-{SAM2_LOGIT_CLAMP:g}, {SAM2_LOGIT_CLAMP:g}]")
    return probs


def logits_mask_dice(run_dir: Union[str, Path], record: Mapping[str, Any]) -> Optional[float]:
    """Dice between ``upsample_logits(saved logits) > 0`` and the record's 840x840 mask (``None`` without both)."""
    rel, mp = (record.get("signals") or {}).get("x_mask_logits_path"), record.get("mask_path")
    if not rel or not mp:
        return None
    run_dir = Path(run_dir)
    hard = upsample_logits(read_mask_logits(run_dir / rel), (FRAME_SIZE, FRAME_SIZE)) > 0
    mask = read_mask_png(run_dir / mp)
    total = int(hard.sum()) + int(mask.sum())
    return 1.0 if total == 0 else 2.0 * int(np.logical_and(hard, mask).sum()) / total


# --------------------------------------------------------------------------- run check


def validate_sidecars(run_dir: Union[str, Path], *, max_problems: int = 200) -> List[str]:
    """Check a MedReasoner run's side files against its records; returns problems (empty = valid).

    Every successful record with log-probs (``seq_logprob`` not null) must
    point to a valid coordinate-token file for its own (item, sample) whose
    ``n_tokens``, token count, mean entropy and ``parse_ok`` agree with the
    record's ``x_n_tokens``, ``x_n_coord_tokens``, ``coord_token_entropy`` and
    ``x_parse_ok``. Sample 0 records with a mask must point to a valid logit
    map when ``meta.json["x_mask_logits"]`` says they were saved; other
    records must not.
    """
    from inference.common.writer import load_predictions

    run_dir = Path(run_dir)
    probs: List[str] = []

    def bad(msg: str) -> None:
        if len(probs) < max_problems:
            probs.append(msg)

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    k = meta.get("logprob_top_k")
    logits_meta = meta.get("x_mask_logits") or {}
    want_logits = bool(logits_meta.get("saved"))
    shape = tuple(logits_meta["shape"]) if logits_meta.get("shape") else None
    for rec in load_predictions(run_dir):
        if rec.get("error"):
            continue
        where = f"({rec['item_id']!r}, {rec['sample_idx']})"
        sig = rec["signals"]
        rel = sig.get("x_coord_tokens_path")
        if sig.get("seq_logprob") is not None and not rel:
            bad(f"{where}: log-probs present but no x_coord_tokens_path")
        if rel:
            try:
                payload = read_coord_tokens(run_dir / rel)
            except (OSError, ValueError) as exc:
                bad(f"{where}: cannot read {rel}: {exc}")
            else:
                for p in validate_coord_tokens(payload):
                    bad(f"{where}: {rel}: {p}")
                if (payload.get("item_id"), payload.get("sample_idx")) != (rec["item_id"], rec["sample_idx"]):
                    bad(f"{where}: {rel} belongs to ({payload.get('item_id')!r}, {payload.get('sample_idx')})")
                if k is not None and payload.get("logprob_top_k") != k:
                    bad(f"{where}: {rel} logprob_top_k differs from meta.json")
                if payload.get("n_tokens") != sig.get("x_n_tokens"):
                    bad(f"{where}: n_tokens {payload.get('n_tokens')} != x_n_tokens {sig.get('x_n_tokens')}")
                toks = payload.get("tokens") or []
                if len(toks) != sig.get("x_n_coord_tokens", len(toks)):
                    bad(f"{where}: {len(toks)} coordinate tokens but x_n_coord_tokens={sig.get('x_n_coord_tokens')}")
                cte = sig.get("coord_token_entropy")
                ents = [t.get("entropy") for t in toks]
                if (cte is None) != (not toks) or (cte is not None and all(_is_num(e) for e in ents)
                                                    and not math.isclose(float(np.mean(ents)), cte, rel_tol=1e-9, abs_tol=1e-12)):
                    bad(f"{where}: mean token entropy in {rel} does not reproduce coord_token_entropy")
                if payload.get("parse_ok") != sig.get("x_parse_ok"):
                    bad(f"{where}: parse_ok differs from x_parse_ok")
        lrel = sig.get("x_mask_logits_path")
        if lrel and rec["sample_idx"] != 0:
            bad(f"{where}: mask logits are saved for sample 0 only")
        if want_logits and rec["sample_idx"] == 0 and rec["mask_path"] is not None and not lrel:
            bad(f"{where}: sample 0 has a mask but no x_mask_logits_path")
        if lrel:
            try:
                arr = read_mask_logits(run_dir / lrel)
            except (OSError, ValueError) as exc:
                bad(f"{where}: cannot read {lrel}: {exc}")
            else:
                for p in validate_mask_logits(arr, shape):
                    bad(f"{where}: {lrel}: {p}")
    return probs
