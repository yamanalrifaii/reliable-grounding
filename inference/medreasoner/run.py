"""MedReasoner-{Soft,Hard}-7B on the corrected U-MRG-14K test set -> cached predictions.

Pipeline per item (mirrors PRIS-CV/MedReasoner @ 920fc2c ``eval/eval.py`` +
``eval/statistic.py``; details in :mod:`.prompt`, :mod:`.parse`,
:mod:`.engine`, :mod:`.medsam2`):

1. image from the PNG cache (stored RGB, 840x840; checked);
2. upstream user prompt with ``items.prompt_medreasoner`` (verbatim,
   plan §16 Amendment 1; ``prompt.question_text``) as ``{Question}``, rendered with the
   checkpoint's chat template;
3. vLLM: greedy chain (sample_idx 0) + K seeded sampled chains (1..K),
   ``logprobs=20``;
4. each chain parsed exactly like ``eval/utils.py``; parse failures are
   recorded with no mask (upstream scores them Dice 0);
5. MedSAM2 on the parsed prompts in the three modes of ``statistic.py``
   (points, box, points+box; multimask, keep the best predicted IoU). The
   record's mask is points+box (the paper's main setting); the box-only and
   points-only masks are saved next to it (``masks_box/``, ``masks_points/``)
   so all three upstream Dice columns can be re-scored offline.

Signals per record (schema names first, then ``x_`` extras):

* ``seq_logprob``, ``mean_token_entropy`` (all generated tokens incl. EOS),
  ``coord_token_entropy`` (digit tokens inside ``[...]`` of the parsed answer);
* ``seg_pred_iou`` / ``seg_multimask_ious`` (points+box call),
  ``seg_prompt_agreement`` (mean pairwise Dice of the three kept masks),
  ``box_out_of_image`` (filled by the writer from ``pred_box``);
* ``x_parse_ok``, ``x_parse_error``, ``x_finish_reason``, ``x_n_tokens``,
  ``x_mean_logprob``, ``x_answer_mean_logprob``, ``x_coord_mean_logprob``,
  ``x_answer_token_entropy``, ``x_think_token_entropy``,
  ``x_seg_pred_iou_{box,points}``, ``x_seg_multimask_ious_{box,points}``,
  ``x_seg_object_score_logit[_{box,points}]``, ``x_dice_{points_box,points_joint,box_joint}``,
  ``x_box_inverted`` (+ ``x_pred_box_raw`` when the model's box had x1 > x2;
  ``pred_box`` is stored sorted, MedSAM2 got the raw box like upstream),
  ``x_mask_box_path``, ``x_mask_points_path``;
* side files for the analysis (:mod:`.sidecars`, plan §6.1):
  ``x_coord_tokens_path`` (every chain with log-probs: per coordinate-digit
  token the string, id, log-prob, rank, top-20 ids and log-probs, entropy and
  coordinate/place of its digits, for PACE) and ``x_mask_logits_path``
  (sample 0 with a mask: MedSAM2's low-res logits of the kept joint mask,
  float32 256x256, for SDC); null where not applicable. A chain that fails
  after writing some of its side files becomes an error record, and those
  files are deleted again (error records have no side files).

``--dry-run`` replaces vLLM and MedSAM2 with ``inference.common.DryRunModel``
and runs everything else (cache, prompt rendering, request planning, parsing,
token spans, three-way segmentation bookkeeping, writing, validation) with
no torch installed.

Usage: see ``inference/medreasoner/README.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from inference.common.cli import (
    add_common_args, image_cache_from_args, resolve_run_id, sample_indices_from_args, select_from_args,
    setup_logging,
)
from inference.common.dryrun import DryRunModel
from inference.common.entropy import ESTIMATORS, TokenLogprobs
from inference.common.items import Item
from inference.common.loop import Prediction, run_batched
from inference.common.masks import encode_mask_png, resize_nearest
from inference.common.paths import FRAME_SIZE
from inference.common.runtime import format_exception, format_traceback
from inference.common.writer import RunWriter, decoding_config, validate_run

from . import UPSTREAM_COMMIT, UPSTREAM_REPO
from . import prompt as P
from .engine import CHECKPOINTS, ChainOutput, SamplingConfig, StubReasoner, VllmReasoner, _stub_text, plan_requests
from .medsam2 import (
    DEFAULT_SAM2_CONFIG, MEDSAM2_FILE, MEDSAM2_HF_ID, MEDSAM2_REVISION, MEDSAM2_SHA256, MedSam2Predictor,
    StubPredictor, checkpoint_sha256, sam_input, segment_three_ways,
)
from .parse import ParsedAnswer, answer_token_spans, parse_answer, think_token_span
from .sidecars import (
    COORD_TOKENS_FORMAT, SAM2_LOGIT_CLAMP, atomic_write_bytes, build_coord_tokens, kept_low_res_logits,
    validate_sidecars, write_coord_tokens, write_mask_logits,
)

log = logging.getLogger("inference.medreasoner")

MODEL_NAMES = {"soft": "medreasoner-soft-7b", "hard": "medreasoner-hard-7b"}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m inference.medreasoner.run", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_k=8)
    m = ap.add_argument_group("reasoner (vLLM 0.8.5)")
    m.add_argument("--variant", choices=sorted(CHECKPOINTS), default="soft", help="MedReasoner-Soft-7B or -Hard-7B")
    m.add_argument("--model-path", default=None, help="HF id or local snapshot dir (default: the variant's HF id)")
    m.add_argument("--revision", default=None, help="HF revision (default: the pinned commit for the variant)")
    m.add_argument("--prompt-variant", choices=P.PROMPT_VARIANTS, default="eval",
                   help="'eval' = eval/eval.py prompt (default, paper numbers); 'train' = rl_dataset.py prompt")
    m.add_argument("--temperature", type=float, default=1.0, help="sampled chains 1..K (sample 0 is greedy)")
    m.add_argument("--top-p", type=float, default=1.0, help="sampled chains 1..K")
    m.add_argument("--top-k", type=int, default=-1, help="sampled chains 1..K; -1 disables (overrides the released top_k=1)")
    m.add_argument("--repetition-penalty", type=float, default=1.05, help="all chains (generation_config.json value)")
    m.add_argument("--max-new-tokens", type=int, default=2048, help="eval/eval.py L111")
    m.add_argument("--logprobs", type=int, default=20, help="top-k log-probs per token (vLLM max 20)")
    m.add_argument("--sampling-seed", type=int, default=0, help="base seed; chain j of item i uses seed(i) + j - 1")
    m.add_argument("--entropy-estimator", choices=[e for e in ESTIMATORS if e != "upper"], default="lower",
                   help="top-k entropy estimator (\"upper\" needs the vocabulary size and is not offered)")
    m.add_argument("--batch-size", type=int, default=32, help="items per vLLM generate() call")
    m.add_argument("--tensor-parallel-size", type=int, default=1)
    m.add_argument("--gpu-memory-utilization", type=float, default=0.80,
                   help="vLLM share of GPU memory; leave ~2 GB for MedSAM2 in the same process")
    m.add_argument("--max-model-len", type=int, default=8192)
    m.add_argument("--enforce-eager", action="store_true", help="disable CUDA graphs (debugging)")
    s = ap.add_argument_group("segmenter (frozen MedSAM2)")
    s.add_argument("--sam2-root", default=os.environ.get("RG_SAM2_ROOT"),
                   help="dir containing the sam2 package: <MedReasoner checkout>/sam_zoo (env RG_SAM2_ROOT)")
    s.add_argument("--sam2-config", default=DEFAULT_SAM2_CONFIG, help="config name inside <sam2-root>/sam2")
    s.add_argument("--sam2-checkpoint", default=os.environ.get("RG_MEDSAM2_CKPT"),
                   help="path to MedSAM2_latest.pt (env RG_MEDSAM2_CKPT)")
    s.add_argument("--sam-device", default="cuda")
    s.add_argument("--no-prompt-masks", action="store_true", help="do not save the box-only / points-only masks")
    s.add_argument("--no-mask-logits", action="store_true",
                   help="do not save sample 0's low-res MedSAM2 logits (needed for S_sdc, plan §6.1; debugging only)")
    return ap


def code_files() -> List[Path]:
    """Files fingerprinted into ``meta.json`` ``x_code_sha256`` (the only code provenance outside git).

    Every module of this package (prompt, parsing, engines, MedSAM2, the PACE/SDC
    side files) and of ``inference.common`` (records, entropy estimators,
    mask resampling), so a change to anything that shapes a record or a side
    file changes the fingerprint.
    """
    here = Path(__file__).resolve().parent
    return sorted(here.glob("*.py")) + sorted((here.parent / "common").glob("*.py"))


def write_aux_mask(writer: RunWriter, item_id: str, sample_idx: int, subdir: str, mask: Any) -> str:
    """Write an extra 840x840 0/255 PNG under ``<run>/<subdir>/`` atomically; returns its relative path."""
    path, rel = writer.aux_path(item_id, sample_idx, subdir, ".png")
    atomic_write_bytes(path, encode_mask_png(resize_nearest(mask, (FRAME_SIZE, FRAME_SIZE))))
    return rel


def _mean(values: np.ndarray, idx: Sequence[int]) -> Optional[float]:
    return float(values[np.asarray(idx, dtype=int)].mean()) if len(idx) else None


def token_stats(chain: ChainOutput, k: int, estimator: str) -> Optional[Tuple[TokenLogprobs, np.ndarray]]:
    """``(TokenLogprobs, per-token entropies)`` of one chain, or ``None`` without log-probs."""
    tl = chain.token_logprobs(k)
    if tl is None:
        return None
    return tl, tl.entropies(estimator)


def text_signals(chain: ChainOutput, k: int, estimator: str,
                 stats: Optional[Tuple[TokenLogprobs, np.ndarray]] = None) -> Dict[str, Any]:
    """Token-level signals of one chain (``None`` values when the engine returned no log-probs).

    ``x_n_tokens`` counts every generated token including the final EOS (vLLM
    keeps it in ``token_ids`` and ``logprobs``; ``v1/engine/detokenizer.py``
    L111), the denominator of S_conf = exp(seq_logprob / x_n_tokens).
    """
    sig: Dict[str, Any] = {"x_finish_reason": chain.finish_reason, "x_n_tokens": len(chain.token_ids)}
    if stats is None:
        stats = token_stats(chain, k, estimator)
    if stats is None:
        return sig
    tl, ent = stats
    lp = np.asarray(tl.logprobs, dtype=np.float64)
    coord_idx, answer_idx = answer_token_spans(tl.tokens)
    think_idx = think_token_span(tl.tokens)
    sig.update(
        seq_logprob=tl.seq_logprob(),
        mean_token_entropy=float(ent.mean()) if ent.size else None,
        coord_token_entropy=_mean(ent, coord_idx),
        x_mean_logprob=float(lp.mean()) if lp.size else None,
        x_answer_mean_logprob=_mean(lp, answer_idx),
        x_coord_mean_logprob=_mean(lp, coord_idx),
        x_answer_token_entropy=_mean(ent, answer_idx),
        x_think_token_entropy=_mean(ent, think_idx),
        x_n_coord_tokens=len(coord_idx),
    )
    return sig


class Pipeline:
    """Holds the engines and the writer; ``batch_fn`` is what :func:`run_batched` calls."""

    def __init__(self, args: argparse.Namespace, cfg: SamplingConfig, reasoner: Any, predictor: Any,
                 cache: Any, writer: RunWriter, stub: Optional[DryRunModel]) -> None:
        self.args, self.cfg, self.reasoner, self.predictor = args, cfg, reasoner, predictor
        self.cache, self.writer, self.stub = cache, writer, stub

    # ------------------------------------------------------------------ per chain

    def coord_tokens_path(self, item: Item, s: int, chain: ChainOutput, parsed: ParsedAnswer,
                          stats: Optional[Tuple[TokenLogprobs, np.ndarray]]) -> Optional[str]:
        """Write the chain's coordinate-token file (PACE, plan §6.1); ``None`` without log-probs."""
        if stats is None or chain.logprobs is None:
            return None
        tl, ent = stats
        payload = build_coord_tokens(
            item_id=item["item_id"], sample_idx=s, tokens=tl.tokens, token_ids=chain.token_ids, steps=chain.logprobs,
            entropies=ent, k=self.cfg.logprobs, estimator=self.args.entropy_estimator, parsed=parsed,
        )
        return write_coord_tokens(self.writer, item["item_id"], s, payload)

    def chain_prediction(self, item: Item, s: int, chain: ChainOutput, parsed: ParsedAnswer) -> Prediction:
        """The record of one chain. Side files are written as the signals are built; if anything then
        raises (e.g. a CUDA OOM in MedSAM2), the ones already written are deleted before the exception
        propagates, because the chain becomes an error record and those have no side files
        (``schema/predictions.md``)."""
        sig: Dict[str, Any] = {}
        try:
            return self._chain_record(item, s, chain, parsed, sig)
        except BaseException:
            self.writer.discard_side_files(item["item_id"], s, sig)
            raise

    def _chain_record(self, item: Item, s: int, chain: ChainOutput, parsed: ParsedAnswer,
                      sig: Dict[str, Any]) -> Prediction:
        """Body of :meth:`chain_prediction`; fills ``sig`` in place so written side files can be found."""
        stats = token_stats(chain, self.cfg.logprobs, self.args.entropy_estimator)
        sig.update(text_signals(chain, self.cfg.logprobs, self.args.entropy_estimator, stats))
        sig["x_parse_ok"] = parsed.ok
        sig["x_parse_error"] = parsed.reason
        sig["x_coord_tokens_path"] = self.coord_tokens_path(item, s, chain, parsed, stats)
        sig["x_mask_logits_path"] = None
        if not parsed.ok:
            return Prediction(mask=None, text=chain.text, signals=sig)
        assert parsed.box is not None and parsed.points is not None
        if isinstance(self.predictor, StubPredictor):
            self.predictor.set_context(item, s)
        three = segment_three_ways(self.predictor, parsed.box, parsed.points)
        mask, iou = three.joint.best()
        if s == 0 and not self.args.no_mask_logits:
            logits = kept_low_res_logits(three.joint.low_res_logits, three.joint.best_index())
            if logits is not None:
                sig["x_mask_logits_path"] = write_mask_logits(self.writer, item["item_id"], s, logits)
        pw = three.pairwise_dice()
        sig.update(
            seg_pred_iou=iou,
            seg_multimask_ious=[float(v) for v in three.joint.scores],
            seg_prompt_agreement=three.agreement(),
            x_seg_pred_iou_box=three.box.best()[1],
            x_seg_pred_iou_points=three.points.best()[1],
            x_seg_multimask_ious_box=[float(v) for v in three.box.scores],
            x_seg_multimask_ious_points=[float(v) for v in three.points.scores],
            x_seg_object_score_logit=three.joint.object_score_logit,
            x_seg_object_score_logit_box=three.box.object_score_logit,
            x_seg_object_score_logit_points=three.points.object_score_logit,
            x_dice_points_box=pw["points_box"], x_dice_points_joint=pw["points_joint"], x_dice_box_joint=pw["box_joint"],
            x_box_inverted=parsed.box_inverted,
        )
        if parsed.box_inverted:
            sig["x_pred_box_raw"] = list(parsed.box)
        if not self.args.no_prompt_masks:
            sig["x_mask_box_path"] = write_aux_mask(self.writer, item["item_id"], s, "masks_box", three.box.best()[0])
            sig["x_mask_points_path"] = write_aux_mask(self.writer, item["item_id"], s, "masks_points", three.points.best()[0])
        return Prediction(mask=mask, text=chain.text, pred_box=parsed.sorted_box, pred_points=parsed.points, signals=sig)

    def _error(self, item: Item, s: int, exc: BaseException, text: str = "") -> Prediction:
        self.writer.log_error(item["item_id"], s, format_traceback(exc))
        return Prediction(text=text, error=format_exception(exc))

    def postprocess_item(self, item: Item, image: Any, chains: Dict[int, ChainOutput]) -> Dict[int, Prediction]:
        parsed: Dict[int, Any] = {}
        for s, ch in chains.items():  # parse_answer does not raise; if it ever did, only that chain errors
            try:
                parsed[s] = parse_answer(ch.text)
            except Exception as exc:  # noqa: BLE001
                parsed[s] = exc
        if any(isinstance(p, ParsedAnswer) and p.ok for p in parsed.values()):
            try:
                self.predictor.set_image(sam_input(image))  # statistic.py L196: once per image
            except Exception as exc:  # noqa: BLE001
                return {s: self._error(item, s, exc, ch.text) for s, ch in chains.items()}
        out: Dict[int, Prediction] = {}
        for s in sorted(chains):
            try:
                if isinstance(parsed[s], BaseException):
                    raise parsed[s]
                if self.stub is not None:
                    self.stub.maybe_fail(item, s)  # dry run: exercise per-chain error capture
                out[s] = self.chain_prediction(item, s, chains[s], parsed[s])
            except Exception as exc:  # noqa: BLE001
                out[s] = self._error(item, s, exc, chains[s].text)
        return out

    # ------------------------------------------------------------------ per batch

    def batch_fn(self, chunk: List[Tuple[Item, List[int]]]) -> List[Dict[int, Prediction]]:
        results: List[Optional[Dict[int, Prediction]]] = [None] * len(chunk)
        images: Dict[int, Any] = {}
        gen_batch, owners = [], []
        for ci, (item, idxs) in enumerate(chunk):
            try:
                image = self.cache.load(item)
                if image.size != (FRAME_SIZE, FRAME_SIZE):
                    raise ValueError(f"expected an {FRAME_SIZE}x{FRAME_SIZE} image, got {image.size}")
                rgb = image.convert("RGB")  # qwen_vl_utils fetch_image -> to_rgb (eval.py L108 path)
                text = self.reasoner.build_prompt(P.question_text(item), rgb)
                for req in plan_requests(item["item_id"], idxs, self.cfg):
                    gen_batch.append((item, text, rgb, req))
                    owners.append(ci)
                images[ci] = image
            except Exception as exc:  # noqa: BLE001
                results[ci] = {s: self._error(item, s, exc) for s in idxs}
        outputs = self.reasoner.generate(gen_batch)  # an engine failure re-runs the chunk item by item
        chains: Dict[int, Dict[int, ChainOutput]] = {}
        for (_, _, _, req), ci, outs in zip(gen_batch, owners, outputs):
            for s, ch in zip(req.sample_indices, outs):
                chains.setdefault(ci, {})[s] = ch
        for ci, (item, idxs) in enumerate(chunk):
            if results[ci] is None:
                results[ci] = self.postprocess_item(item, images[ci], chains.get(ci, {}))
        return [r or {} for r in results]


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    hf_id, pinned = CHECKPOINTS[args.variant]
    revision = args.revision or pinned
    model_path = args.model_path or hf_id
    model_name = MODEL_NAMES[args.variant]
    cfg = SamplingConfig(
        K=args.k_samples, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        repetition_penalty=args.repetition_penalty, max_tokens=args.max_new_tokens, logprobs=args.logprobs,
        sampling_seed=args.sampling_seed,
    )
    sample_idx = sample_indices_from_args(args)
    items = select_from_args(args)
    cache = image_cache_from_args(args)
    run_id = resolve_run_id(args)

    extra: Dict[str, Any] = {
        "x_upstream": f"{UPSTREAM_REPO}@{UPSTREAM_COMMIT} (eval/eval.py, eval/utils.py, eval/statistic.py)",
        "x_prompt_template_sha256": P.USER_PROMPT_TEMPLATE_SHA256,
        "x_question": "items.jsonl prompt_medreasoner, verbatim (plan §16 Amendment 1)",
        "x_model_path": model_path,
        "x_coord_tokens": {
            "format": COORD_TOKENS_FORMAT, "signal": "x_coord_tokens_path", "samples": "all chains with log-probs",
            "path": "coord_tokens/<item_id_safe>__<sample_idx>.json", "spec": "inference/medreasoner/sidecars.py",
        },
        "x_mask_logits": {
            "saved": not args.no_mask_logits, "signal": "x_mask_logits_path", "samples": [0],
            "path": "mask_logits/<item_id_safe>__0.npy", "dtype": "float32",
            "source": "SAM2ImagePredictor.predict(...)[2][kept index] of the points+box call",
            "clamp": [-SAM2_LOGIT_CLAMP, SAM2_LOGIT_CLAMP],
            "upsample": "bilinear, align_corners=False, to 840x840 (SAM2Transforms.postprocess_masks); > 0 = mask",
        },
    }
    stub: Optional[DryRunModel] = None
    if args.dry_run:
        stub = DryRunModel(seed=args.sampling_seed, top_k=cfg.logprobs, text_format=_stub_text,
                           fail_prob=args.dry_run_fail_prob)
        reasoner: Any = StubReasoner(stub, cfg, args.prompt_variant)
        predictor: Any = StubPredictor(stub)
        extra["x_segmenter_image_size"] = predictor.image_size
    else:
        if not args.sam2_root or not args.sam2_checkpoint:
            raise SystemExit("--sam2-root and --sam2-checkpoint are required (see README)")
        # vLLM first: its engine process must start before this process initialises CUDA.
        reasoner = VllmReasoner(
            model_path, revision, cfg, prompt_variant=args.prompt_variant,
            tensor_parallel_size=args.tensor_parallel_size, gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len, enforce_eager=args.enforce_eager, engine_seed=args.sampling_seed,
        )
        predictor = MedSam2Predictor(args.sam2_root, args.sam2_config, args.sam2_checkpoint, device=args.sam_device)
        sha = checkpoint_sha256(args.sam2_checkpoint)
        if sha != MEDSAM2_SHA256:
            log.warning("MedSAM2 checkpoint sha256 %s differs from %s@%s/%s", sha, MEDSAM2_HF_ID, MEDSAM2_REVISION,
                        MEDSAM2_FILE)
        extra.update(x_sam2_root=str(args.sam2_root), x_sam2_checkpoint=str(args.sam2_checkpoint),
                     x_sam2_checkpoint_sha256=sha, x_segmenter_image_size=predictor.image_size)
    extra["x_vision_input_hw"] = list(reasoner.vision_hw)
    extra["x_mask_logits"]["shape"] = [predictor.image_size // 4, predictor.image_size // 4]

    weights = {
        "reasoner": f"{hf_id}@{revision}",
        "segmenter": f"{MEDSAM2_HF_ID}@{MEDSAM2_REVISION}/{MEDSAM2_FILE}",
        "segmenter_code": f"{UPSTREAM_REPO}@{UPSTREAM_COMMIT}/sam_zoo/sam2",
        "segmenter_config": args.sam2_config,
    }
    decoding = decoding_config(
        temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k, max_new_tokens=cfg.max_tokens, K=cfg.K,
        sample_idx_0="greedy", repetition_penalty=cfg.repetition_penalty, sampling_seed=cfg.sampling_seed,
        prompt_variant=args.prompt_variant, engine="vllm-offline", dtype="bfloat16",
        segmenter_prompts="points|box|points+box, multimask best; record mask = points+box",
    )
    notes = ("MedReasoner adapter (inference/medreasoner). Sample 0 greedy, 1..K seeded samples; "
             "MedSAM2 masks for points+box (record), box and points (masks_box/, masks_points/).")
    with RunWriter.for_run(
        args.runs_dir, model_name, run_id, weights=weights, decoding=decoding, logprob_top_k=cfg.logprobs,
        entropy_estimator=args.entropy_estimator, notes=notes, extra_meta=extra, shard=args.shard,
        dry_run=args.dry_run, resume=not args.no_resume, retry_errors=not args.no_retry_errors,
        code_files=code_files(),
        env_packages=("hydra-core", "omegaconf", "iopath", "qwen-vl-utils"),
    ) as writer:
        pipe = Pipeline(args, cfg, reasoner, predictor, cache, writer, stub)
        work = writer.pending(items, sample_idx)
        stats = run_batched(writer, work, pipe.batch_fn, batch_size=args.batch_size,
                            max_consecutive_errors=args.max_consecutive_errors)
    problems = validate_run(writer.run_dir) + validate_sidecars(writer.run_dir)
    print(json.dumps({
        "run_dir": str(writer.run_dir), "items_selected": len(items), "items_run": stats.items,
        "records_written": stats.records, "errors": stats.errors, "n_items": writer.meta["n_items"],
        "elapsed_s": round(stats.elapsed_s, 2), "problems": problems[:20],
    }, indent=2), file=sys.stdout)
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
