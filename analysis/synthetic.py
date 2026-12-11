"""Synthetic runs in the cached-prediction format, for testing the analysis blind (plan Sec. 13).

:func:`write_synthetic_run` writes ``runs/<model>/<run_id>/`` exactly as ``schema/predictions.md``
describes, including MedReasoner's side files (``coord_tokens/*.json`` in format
``rg-coord-tokens/1`` and ``mask_logits/*.npy``), plus a ``scores.parquet`` with the scorer's
columns. Nothing is derived from ground-truth masks: Dice values are drawn from a latent outcome,
and masks are rectangles placed so that the K sampled chains agree with the greedy mask after a
hit and scatter after a miss (except a "confidently wrong" share ``u`` of misses). Every signal
depends on the latent outcome with known strength, so tests can check directions, and the
coordinate-token entropies are chosen so that S_pace is computable by hand.

The generator is deterministic given ``seed`` and the item list. It is not a model of any real
system and says nothing about real performance.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from benchmark.metrics import box_iou, point_dice
from rgcal.predictions import safe_item_ids

__all__ = ["SyntheticModel", "write_synthetic_run", "coord_token_payload", "select_items"]

SIZE = 840
LOGIT_SIZE = 32
COORD_NAMES = ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "points_1_x", "points_1_y", "points_2_x", "points_2_y")


@dataclass(frozen=True)
class SyntheticModel:
    """Latent-outcome model: P(hit) = sigmoid(base + cell_shift[cell] + volume effect + leak_bonus * leaked).

    ``k`` sampled chains; ``memorise_scaling`` is the share of leaked mis-scaled items whose box
    follows the released (mis-scaled) target; ``side_files`` writes the PACE/SDC side files."""

    model: str = "medreasoner-soft-7b"
    run_id: str = "synthetic"
    base: float = 0.3
    leak_bonus: float = 0.8
    confident_wrong: float = 0.1
    k: int = 3
    empty_rate: float = 0.03
    emits_boxes: bool = True
    memorise_scaling: float = 0.0
    side_files: bool = True
    iou_signal: float = 1.0
    image_variant: str = "released-grey"
    seed: int = 0


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _rect_mask(box: Sequence[float]) -> np.ndarray:
    m = np.zeros((SIZE, SIZE), dtype=np.uint8)
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = max(0, min(x1, x2)), min(SIZE - 1, max(x1, x2))
    y1, y2 = max(0, min(y1, y2)), min(SIZE - 1, max(y1, y2))
    if x2 > x1 and y2 > y1:
        m[y1:y2 + 1, x1:x2 + 1] = 255
    return m


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def coord_token_payload(item_id: str, sample_idx: int, values: Sequence[int], entropies: Sequence[Sequence[float]],
                        *, n_tokens: int = 40, parse_ok: bool = True) -> dict[str, Any]:
    """A ``rg-coord-tokens/1`` record for 8 integer coordinates, one token per digit (as with the
    Qwen2.5 tokenizer). ``entropies[c][l]`` is the entropy of digit ``l`` (most significant first)
    of coordinate ``c``; its ``place`` is ``L - 1 - l``."""
    tokens, coords, pos = [], [], 10
    for c, (v, ents) in enumerate(zip(values, entropies)):
        text = str(int(v))
        coords.append({"coord": c, "name": COORD_NAMES[c], "text": text, "value": int(v)})
        L = len(text)
        for l, ch in enumerate(text):
            h = float(ents[l])
            tokens.append({"pos": pos, "token_id": 15 + int(ch), "token": ch, "logprob": -0.1, "rank": 1,
                           "top_token_ids": [15 + int(ch)], "top_logprobs": [-0.1], "entropy": h,
                           "digits": [{"coord": c, "place": L - 1 - l}]})
            pos += 1
    return {"format": "rg-coord-tokens/1", "item_id": item_id, "sample_idx": int(sample_idx), "logprob_top_k": 20,
            "entropy_estimator": "lower", "n_tokens": int(max(n_tokens, pos + 2)), "answer_found": True,
            "parse_ok": bool(parse_ok), "coords_match_parsed": True if parse_ok else None, "coords": coords,
            "tokens": tokens}


def select_items(items: pd.DataFrame, n_volumes_per_cell: int = 12, *, seed: int = 0,
                 extra_leaked_ct_mri: int = 10) -> pd.DataFrame:
    """A small layout-preserving subset of the item table: ``n_volumes_per_cell`` clean_MedReasoner
    volume groups per group6 cell (all their items, at most 4 per volume), plus some leaked CT/MRI
    volumes (for H6b)."""
    rng = np.random.default_rng(seed)
    picks = []
    for cell, part in items[items["clean_MedReasoner"].astype(bool)].groupby("group6"):
        vols = part["volume_group"].unique()
        picks.extend(rng.choice(vols, size=min(n_volumes_per_cell, vols.size), replace=False))
    leak = items[(~items["clean_MedReasoner"].astype(bool)) & items["group6"].isin(["CT", "MRI"])]
    lv = leak["volume_group"].unique()
    picks.extend(rng.choice(lv, size=min(extra_leaked_ct_mri, lv.size), replace=False))
    sub = items[items["volume_group"].isin(set(picks))]
    sub = sub.groupby("volume_group", group_keys=False).head(4)
    return sub.reset_index(drop=True)


def write_synthetic_run(runs_dir: str | Path, items: pd.DataFrame, spec: SyntheticModel = SyntheticModel()) -> Path:
    """Write one synthetic run (with ``scores.parquet``) for every item of ``items`` (the analysis
    item table: ``item_id``, ``group6``, ``volume_group``, ``clean_MedReasoner``, ``gt_box``,
    ``gt_box_released``, ``gt_points``, ``gt_points_released``, ``mis_scaled``); returns the run
    directory."""
    run_dir = Path(runs_dir) / spec.model / spec.run_id
    for sub in ("masks", "coord_tokens", "mask_logits"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    safe = safe_item_ids(items["item_id"].astype(str))
    rng = np.random.default_rng(spec.seed)
    cell_shift = {"CT": 0.0, "MRI": 0.2, "XR+MG": 0.4, "ENDO+DERM+FUNDUS+OCT": 0.3, "PATH": -0.3, "US": -0.5}
    recs, scores = [], []
    for _, it in items.iterrows():
        iid = str(it["item_id"])
        sid = safe[iid]
        vol_eff = (int(hashlib.sha1(str(it["volume_group"]).encode()).hexdigest()[:6], 16) % 1000) / 1000 - 0.5
        logit = spec.base + cell_shift.get(str(it["group6"]), 0.0) + vol_eff + \
            (0.0 if bool(it["clean_MedReasoner"]) else spec.leak_bonus)
        hit = rng.random() < _sigmoid(logit)
        empty = rng.random() < spec.empty_rate
        dice = 0.0 if empty else float(rng.uniform(0.6, 0.95) if hit else rng.uniform(0.0, 0.45))
        gb = [float(v) for v in it["gt_box"]]
        if bool(it["mis_scaled"]) and not bool(it["clean_MedReasoner"]) and rng.random() < spec.memorise_scaling:
            base_box = [float(v) for v in it["gt_box_released"]]
        else:
            base_box = gb
        jit = rng.normal(0, 4 if hit else 120, size=2)
        pred = [base_box[0] + jit[0], base_box[1] + jit[1], base_box[2] + jit[0], base_box[3] + jit[1]]
        raw = list(pred)
        pred_sorted = [min(pred[0], pred[2]), min(pred[1], pred[3]), max(pred[0], pred[2]), max(pred[1], pred[3])]
        cx, cy = (pred_sorted[0] + pred_sorted[2]) / 2, (pred_sorted[1] + pred_sorted[3]) / 2
        pts = [[cx, cy], [cx + 3, cy + 3]]
        confident = (not hit) and rng.random() < spec.confident_wrong
        quality = 1.0 if (hit or confident) else 0.0
        for k in range(spec.k + 1):
            mask_rel = f"masks/{sid}__{k}.png"
            if k == 0:
                box_k = pred_sorted
                m_empty = empty
            else:
                spread = 3 if quality else 150
                d = rng.normal(0, spread, size=2)
                box_k = [pred_sorted[0] + d[0], pred_sorted[1] + d[1], pred_sorted[2] + d[0], pred_sorted[3] + d[1]]
                m_empty = rng.random() < 0.05
            arr = np.zeros((SIZE, SIZE), dtype=np.uint8) if m_empty else _rect_mask(box_k)
            m_empty = m_empty or not arr.any()
            (run_dir / mask_rel).write_bytes(_png(arr))
            sig: dict[str, Any] = {}
            n_tok = int(rng.integers(150, 400))
            ent_scale = 0.2 if hit else 1.0
            values = [int(round(min(max(v, 0), 999))) for v in (*box_k, *pts[0], *pts[1])]
            ents = [[float(ent_scale * rng.uniform(0.5, 1.5)) for _ in str(v)] for v in values]
            sig["seq_logprob"] = float(-n_tok * (0.15 if hit else 0.35) * rng.uniform(0.8, 1.2))
            sig["x_n_tokens"] = n_tok
            sig["coord_token_entropy"] = float(np.mean([h for e in ents for h in e]))
            sig["x_n_coord_tokens"] = int(sum(len(e) for e in ents))
            sig["seg_pred_iou"] = float(np.clip(0.5 + spec.iou_signal * (0.3 if hit else -0.1) + rng.normal(0, 0.15), 0, 1))
            if spec.side_files:
                rel = f"coord_tokens/{sid}__{k}.json"
                payload = coord_token_payload(iid, k, values, ents, n_tokens=n_tok)
                (run_dir / rel).write_text(json.dumps(payload), encoding="utf-8")
                sig["x_coord_tokens_path"] = rel
                if k == 0 and not m_empty:
                    lrel = f"mask_logits/{sid}__0.npy"
                    lo = np.full((LOGIT_SIZE, LOGIT_SIZE), -8.0, dtype=np.float32)
                    sc = LOGIT_SIZE / SIZE
                    x1, y1, x2, y2 = (int(np.clip(v * sc, 0, LOGIT_SIZE - 1)) for v in box_k)
                    lo[min(y1, y2):max(y1, y2) + 1, min(x1, x2):max(x1, x2) + 1] = 6.0 if hit else 0.8
                    buf = io.BytesIO()
                    np.save(buf, lo, allow_pickle=False)
                    (run_dir / lrel).write_bytes(buf.getvalue())
                    sig["x_mask_logits_path"] = lrel
                else:
                    sig["x_mask_logits_path"] = None
            if k == 0:
                sig["x_pred_box_raw"] = raw
            recs.append({"item_id": iid, "model": spec.model, "run_id": spec.run_id, "sample_idx": k,
                         "mask_path": mask_rel, "mask_empty": bool(m_empty),
                         "pred_box": [float(v) for v in box_k] if spec.emits_boxes else None,
                         "pred_points": pts if spec.emits_boxes else None, "seg_emitted": None,
                         "text": "", "signals": sig, "latency_s": 0.1, "error": None})
        scores.append({"item_id": iid, "sample_idx": 0, "model": spec.model, "run_id": spec.run_id, "dice": dice,
                       "pred_area": 0, "gt_area": 0, "mask_status": "empty" if empty else "ok",
                       "iou_corrected": box_iou(raw, gb) if spec.emits_boxes else np.nan,
                       "iou_released": box_iou(raw, [float(v) for v in it["gt_box_released"]]) if spec.emits_boxes else np.nan,
                       "box_status": "ok" if spec.emits_boxes else "missing", "box_inverted": False,
                       "pdice_corrected": point_dice(pts, it["gt_points"]) if spec.emits_boxes else np.nan,
                       "pdice_released": point_dice(pts, it["gt_points_released"]) if spec.emits_boxes else np.nan,
                       "points_status": "ok" if spec.emits_boxes else "missing", "error": None})
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, allow_nan=False) + "\n")
    meta = {"model": spec.model, "run_id": spec.run_id, "weights": "synthetic", "code_commit": "synthetic",
            "env": {}, "decoding": {"K": spec.k}, "logprob_top_k": 20, "gpu": "none", "started_at": "",
            "finished_at": "", "n_items": int(len(items)), "image_variant": spec.image_variant,
            "notes": "synthetic run (analysis.synthetic); not a model output",
            "x_mask_logits": {"saved": spec.side_files, "shape": [LOGIT_SIZE, LOGIT_SIZE]}}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.DataFrame(scores).to_parquet(run_dir / "scores.parquet", index=False)
    return run_dir
