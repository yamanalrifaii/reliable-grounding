"""Citrus-V-8B adapter (HF ``jdh-algo/Citrus-V-8B-v1.0``) for the U-MRG-14K test split. CONDITIONAL baseline.

Citrus-V's segmentation training data are not enumerated (paper section 3.2.3
and 5.1.2: MeCoVQA-G+ and unnamed public CT pseudo-labels), so U-MRG test
contamination cannot be ruled out. Results are "contamination unknown"
(``inference/citrus_v/README.md``).

Mirrors the official ms-swift PtEngine inference, ``projects/inference.py`` at
jdh-algo/Citrus-V@d3bb13da835e0eb4f079fdec0d1dd3576c8b9a68 (``@d3bb13d`` below):

* environment ``MAX_PIXELS=65535``, ``VIDEO_MAX_PIXELS=50176``,
  ``FPS_MAX_FRAMES=12`` (``projects/inference.py`` L17-20; the README deploy
  command uses the same values), template ``citrus_v_infer`` with
  ``max_length=2048`` and ``PtEngine(model, max_batch_size=1)`` (L22-29);
* request ``InferRequest(messages=[{"role": "user", "content": "<image>\\n..."}],
  images=[path])`` with ``RequestConfig(max_tokens=1024, temperature=0)``
  (L146-166). The template resizes the image with ``qwen_vl_utils.fetch_image``
  under ``MAX_PIXELS`` (``swift/llm/template/template/citrus.py`` L98-129) and
  feeds that same resized image, resized again to 1024x1024 (``DirectResize``,
  Lanczos), to SAM2 (L389-403);
* masks: the ``[SEG]`` hidden state (the token's own position,
  ``get_seg_hidden_states``, ``architectures/citrus_v_transformers.py``
  L620-626) -> ``seg_projector`` -> SAM2-L ``get_sam2_embeddings`` +
  ``inject_language_embd`` (``architectures/sam2_train.py`` L84-147) -> low-res
  256x256 logits -> ``sigmoid > 0.5`` (``citrus_v_transformers.py`` L537-547);
  one mask per ``[SEG]``, merged (``projects/inference.py`` L114-126).

Decode modes (``--decode-mode``):

* ``single-pass`` (default; required for sampled chains): one
  ``mllm.generate`` with the request's generation config, stop words and
  ``output_hidden_states``/``output_logits``, then the upstream mask path on
  *that* chain's hidden states. Text, ``[SEG]`` presence, mask and token
  statistics therefore describe one chain.
* ``official`` (greedy only, a fidelity check): ``engine.infer`` exactly as
  ``projects/inference.py``. Upstream ``CitrusV.generate`` (L487-563) generates
  twice. Pass 1 uses the request config and decides whether ``[SEG]`` occurs.
  Pass 2 runs ``mllm.generate`` *without* the request kwargs
  (``deepcopy_generate_kwargs(useargs=False)``, ``vlm_utils/utils.py`` L3-23),
  i.e. with the mllm's default generation config, and supplies the returned
  text and the masks. Token statistics are not available in this mode, and
  pass 2 may fail on the default ``max_length`` (not verified).

Differences from upstream in ``single-pass``: one generation pass instead of
two; the SAM2 IoU predictions and object score are kept (upstream discards them
in ``inject_language_embd``). SAM2 runs with multimask output here and keeps the
candidate with the highest predicted IoU, so ``seg_pred_iou`` is that
candidate's IoU and ``seg_multimask_ious`` holds all three (first ``[SEG]``;
:func:`sam2_kept_iou`). A ``[SEG]`` emitted as the very last token has no
hidden state upstream either, so it gives ``seg_emitted=true`` with no mask
(``x_seg_decoded=false``).

Weights: the default ``--model-path`` (the HF id) is fetched from Hugging Face
at the pinned ``HF_REVISION`` (:func:`hub_kwargs`; ms-swift would otherwise
look it up on ModelScope); a local directory is used as is.

Run ``python -m inference.citrus_v.run --help``; see ``inference/citrus_v/README.md``.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from inference.common.cli import add_common_args, setup_logging
from inference.common.dryrun import DryRunModel
from inference.common.items import Item
from inference.lisa.segtoken import (
    AdapterSpec,
    ChainOutput,
    StubVocab,
    add_seg_args,
    chain_seed,
    check_image,
    hf_revision_kwargs,
    normalise_thresholds,
    require_model_env,
    run_adapter,
    sampling_from_args,
    step_stats_numpy,
    step_stats_torch,
    stub_mask_logits,
    stub_step_logits,
    threshold_logits,
    upsample_bilinear,
)

log = logging.getLogger("inference.citrus_v")

MODEL = "citrus-v-8b"
HF_REPO = "jdh-algo/Citrus-V-8B-v1.0"
HF_REVISION = "12f7d7f676c23ca87177cf44898e62957a03ebff"  # HF main on 2026-11-04 (lastModified 2025-09-23)
UPSTREAM_REPO = "https://github.com/jdh-algo/Citrus-V"
UPSTREAM_COMMIT = "d3bb13da835e0eb4f079fdec0d1dd3576c8b9a68"
TEMPLATE = "citrus_v_infer"  # projects/inference.py L22, L147
SEG_TOKEN = "[SEG]"
SEG_TOKEN_ID = 151665  # config.json seg_token_idx; template citrus.py L23
OFFICIAL_ENV = {"MAX_PIXELS": "65535", "VIDEO_MAX_PIXELS": "50176", "FPS_MAX_FRAMES": "12"}  # inference.py L18-20
MASK_HW = 256  # SAM2 low-res mask size (sam2_train.py L119-122 returns low_res_masks)


def user_content(instruction_text: str) -> str:
    """Message content as in ``projects/inference.py`` (default query ``'<image>\\n...'``, L146)."""
    return "<image>\n" + instruction_text


def _as_float_array(x: Any) -> np.ndarray:
    """A torch tensor (any dtype/device) or array-like as a float64 numpy array."""
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def sam2_kept_iou(ious: Any) -> Tuple[float, List[float]]:
    """Predicted IoU of the mask SAM2 keeps, and the predicted IoUs of all candidates.

    Citrus-V's SAM2-L config turns multimask output on for language-only
    prompts (``sam2_hiera_l.yaml`` L99, L113-114: ``multimask_output_in_sam:
    true``, ``multimask_min_pt_num: 0``, ``multimask_max_pt_num: 1``; with no
    points ``_use_multimask``, ``third_parts/sam2/modeling/sam2_base.py``
    L776-782, is true). ``_forward_sam_heads`` (``architectures/sam2_base.py``
    L244-249) then keeps the candidate at ``argmax(ious)`` as ``low_res_masks``
    and returns all ``ious`` as ``[1, 3]``. The kept mask's IoU is therefore
    the entry at that argmax, not candidate 0. With a single output (``[1, 1]``)
    both coincide.

    Args:
        ious: ``[1, M]`` or ``[M]`` predicted IoUs (torch tensor of any dtype
            and device, or array-like).

    Returns:
        ``(kept_iou, [iou_0, ..., iou_{M-1}])`` as Python floats.
    """
    arr = _as_float_array(ious)
    if arr.ndim == 2:
        if arr.shape[0] != 1:
            raise ValueError(f"expected IoU predictions for one prompt, got shape {arr.shape}")
        arr = arr[0]
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"expected [1, M] IoU predictions, got shape {arr.shape}")
    values = [float(v) for v in arr]
    return values[int(np.argmax(arr))], values  # np.argmax and torch.argmax both take the first maximum


@dataclass
class SegHeadOutput:
    """One ``[SEG]`` embedding through the SAM2 heads.

    Attributes:
        low_res: logits of the kept candidate, ``low_res_masks[0, 0]``
            (256x256; a torch tensor on the GPU path).
        kept_iou: predicted IoU of that same candidate (:func:`sam2_kept_iou`).
        multimask_ious: predicted IoUs of all candidates.
        object_prob: sigmoid of the object-score logit.
    """

    low_res: Any
    kept_iou: float
    multimask_ious: List[float]
    object_prob: float


def decode_seg_embeddings(embeddings: Iterable[Any],
                          decode_one: Callable[[Any], Tuple[Any, Any, Any]]) -> List[SegHeadOutput]:
    """Run each ``[SEG]`` embedding through ``decode_one`` and pair the kept mask with *its* signals.

    Args:
        embeddings: projected ``[SEG]`` embeddings, in generation order.
        decode_one: ``emb -> (low_res_masks [1, 1, h, w], ious [1, M],
            object_score_logits [1, 1])``, i.e. :func:`_inject_language_embd`
            on the GPU path.
    """
    out: List[SegHeadOutput] = []
    for emb in embeddings:
        low_res, ious, obj_logit = decode_one(emb)
        kept, cands = sam2_kept_iou(ious)  # the IoU of low_res_masks, not of candidate 0
        z = float(_as_float_array(obj_logit).reshape(-1)[0])
        out.append(SegHeadOutput(low_res=low_res[0, 0], kept_iou=kept, multimask_ious=cands, object_prob=_sigmoid(z)))
    return out


def _sigmoid(z: float) -> float:
    """Numerically stable logistic function."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def hub_kwargs(model_path: str) -> Dict[str, Any]:
    """ms-swift hub arguments: the pinned HF repo id is fetched from Hugging Face at ``HF_REVISION``.

    ms-swift resolves a bare model id on ModelScope unless ``use_hf`` is set
    (``swift/hub/hub.py`` ``get_hub`` L449-452, ``swift/utils/env.py`` L14-15),
    and Citrus-V is published on Hugging Face only. A local directory needs
    neither (``safe_snapshot_download`` uses an existing path as is).
    """
    rev = hf_revision_kwargs(model_path, HF_REPO, HF_REVISION)
    return {"use_hf": True, **rev} if rev else {}


def qwen_smart_resize(height: int, width: int, factor: int = 28, min_pixels: int = 4 * 28 * 28,
                      max_pixels: int = 16384 * 28 * 28) -> tuple:
    """``qwen_vl_utils.smart_resize`` (qwen-vl-utils 0.0.11), used to report the LLM-side image size."""
    import math

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


# --------------------------------------------------------------------------- real backend (GPU)


def _set_pixel_env(args: argparse.Namespace) -> Dict[str, str]:
    """The official environment; must be set before swift reads it (``patch_qwen_vl_utils``)."""
    env = dict(OFFICIAL_ENV)
    env["MAX_PIXELS"] = str(args.max_pixels)
    if args.min_pixels is not None:
        env["MIN_PIXELS"] = str(args.min_pixels)
    os.environ.update(env)
    return env


class CitrusVBackend:
    """The real model via the Citrus-V fork of ms-swift (CUDA). Heavy imports happen here only."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.sampling = sampling_from_args(args)
        require_model_env(["torch", "transformers", "swift", "pycocotools"], "inference/citrus_v/README.md")
        _set_pixel_env(args)
        os.environ.setdefault("USE_HF", "1")  # any other hub id is also an HF id here (see hub_kwargs)
        hub = hub_kwargs(args.model_path)
        if args.citrus_repo:
            root = Path(args.citrus_repo).expanduser().resolve()
            if not (root / "architectures" / "citrus_v_transformers.py").exists():
                raise SystemExit(f"--citrus-repo {root} is not a Citrus-V checkout")
            sys.path.insert(0, str(root))  # 'architectures' is imported from the repo root
        import torch
        from swift.llm import InferRequest, PtEngine, RequestConfig, get_model_tokenizer, get_template, to_device

        from architectures.citrus_v_transformers import get_seg_hidden_states

        self.torch = torch
        self.InferRequest, self.RequestConfig, self.to_device = InferRequest, RequestConfig, to_device
        self.get_seg_hidden_states = get_seg_hidden_states
        _, processor = get_model_tokenizer(args.model_path, load_model=False, **hub)  # inference.py L24-26
        template = get_template(TEMPLATE, processor)
        template.max_length = 2048
        self.engine = PtEngine(args.model_path, max_batch_size=1, template=template, **hub)  # L28
        self.template = self.engine.default_template
        self.model = self.engine.model
        self.model.eval()
        self.tok = self.template.tokenizer
        seg = self.tok.convert_tokens_to_ids(SEG_TOKEN)
        if int(seg) != int(self.model.seg_token_idx) or int(seg) != SEG_TOKEN_ID:
            raise RuntimeError(f"[SEG] id mismatch: tokenizer {seg}, model {self.model.seg_token_idx}")
        self.seg_idx = int(seg)

    def _request(self, prep: Dict[str, Any]) -> Any:
        return self.InferRequest(messages=[{"role": "user", "content": prep["content"]}], images=[prep["image_path"]])

    def _request_config(self, sample_idx: int) -> Any:
        if sample_idx == 0:
            return self.RequestConfig(max_tokens=self.args.max_new_tokens, temperature=0)  # inference.py L156-159
        s = self.sampling
        return self.RequestConfig(max_tokens=s.max_new_tokens, temperature=s.temperature, top_p=s.top_p, top_k=s.top_k)

    def prepare(self, item: Item, image_path: Path, instruction_text: str) -> Dict[str, Any]:
        prep: Dict[str, Any] = {"content": user_content(instruction_text), "image_path": str(image_path),
                                "inputs": None, "sam_states": None}
        if self.args.decode_mode == "single-pass":
            # As PtEngine._infer: pt mode, encode, collate, to device, pre-forward hook.
            template = self.template
            if getattr(template, "use_model", False):  # pt_engine.py PtEngine._infer
                template.model = self.model
            template.set_mode("pt")
            encoded = template.encode(self._request(prep))
            inputs = self.to_device(template.data_collator([encoded]), self.model.device)
            if hasattr(template, "pre_forward_hook"):
                _, inputs = template.pre_forward_hook(self.model, None, inputs)
            prep["inputs"] = inputs
        return prep

    def chain(self, prep: Dict[str, Any], item: Item, sample_idx: int) -> ChainOutput:
        torch, args = self.torch, self.args
        seed = chain_seed(args.gen_seed, item["item_id"], sample_idx)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if args.decode_mode == "official":
            return self._official(prep)
        return self._single_pass(prep, sample_idx)

    def _official(self, prep: Dict[str, Any]) -> ChainOutput:
        """``projects/inference.py`` L176-185 + ``postprocess_response`` L81-105."""
        from pycocotools import mask as mask_utils

        resp = self.engine.infer([self._request(prep)], self._request_config(0))[0]
        text = resp.choices[0].message.content
        raw = getattr(resp, "raw_response", None)
        if raw is None and hasattr(resp, "to_dict"):
            raw = resp.to_dict().get("raw_response", None)
        rles = (raw or {}).get("seg_masks_rle") or []
        masks = [mask_utils.decode(r).astype(bool) for r in rles]
        mask = None
        if masks:
            mask = masks[0] if self.args.multi_seg == "first" else np.logical_or.reduce(masks)
        return ChainOutput(text=text, seg_emitted=SEG_TOKEN in text, stats=None, mask=mask,
                           extra={"x_decode_mode": "official", "x_seg_decoded": mask is not None,
                                  "seg_multimask_ious": None, "x_seg_masks_decoded": len(masks)})

    def _single_pass(self, prep: Dict[str, Any], sample_idx: int) -> ChainOutput:
        torch, args, model, template = self.torch, self.args, self.model, self.template
        inputs = prep["inputs"]
        request_config = self._request_config(sample_idx)
        self.engine.set_default_max_tokens(request_config, inputs)  # infer_engine.py L184-203, as PtEngine._infer
        gen_cfg = self.engine._prepare_generation_config(request_config)  # pt_engine.py L153-160
        self.engine._add_stop_words(gen_cfg, request_config, template.template_meta)  # L162-165
        gen_kwargs = template.prepare_generate_kwargs({"generation_config": gen_cfg, **inputs}, model=model)  # base.py L680-684
        device = model.device
        with torch.no_grad():
            # CitrusV.generate L499-529 in one pass: request config (pass 1) + hidden states (pass 2).
            out = model.mllm.generate(
                input_ids=inputs["input_ids"], pixel_values=inputs.get("pixel_values"),
                image_grid_thw=inputs.get("image_grid_thw"), attention_mask=inputs.get("attention_mask"),
                generation_config=gen_cfg, stopping_criteria=gen_kwargs.get("stopping_criteria"), use_cache=True,
                output_hidden_states=True, output_logits=True, return_dict_in_generate=True,
            )
            seq = out.sequences[0]
            n_in = inputs["input_ids"].shape[1]
            gen_ids = seq[n_in:].tolist()
            stats = step_stats_torch(list(out.logits), gen_ids, self.seg_idx, k=args.logprob_top_k,
                                     decode=self._decode_one)
            last = torch.cat([step[-1][0] for step in out.hidden_states], dim=0)  # L530-532
            seg_hidden = self.get_seg_hidden_states(last, seq[:-1], self.seg_idx)  # L533-535
            n_seg = sum(1 for t in gen_ids if t == self.seg_idx)
            mask = alt = mask_logits = None
            iou = obj = multi = None
            if seg_hidden.shape[0] > 0:
                all_seg = model.seg_projector(seg_hidden)  # L537
                if prep["sam_states"] is None:  # identical for every chain of an item
                    prep["sam_states"] = model.grounding_encoder.get_sam2_embeddings(inputs["g_pixel_values"].to(device))  # L541
                use = all_seg[:1] if args.multi_seg == "first" else all_seg
                heads = decode_seg_embeddings(use, lambda emb: _inject_language_embd(
                    model.grounding_encoder, prep["sam_states"], emb.unsqueeze(0).unsqueeze(1)))  # L540-542
                maps = [h.low_res.float() for h in heads]  # L544: pred_masks[:, 0], the argmax-IoU candidate
                merged = torch.stack(maps, 0).max(dim=0).values
                mask = (merged.sigmoid() > args.mask_threshold).cpu().numpy()  # L545
                if args.alt_threshold is not None:
                    alt = (merged.sigmoid() > args.alt_threshold).cpu().numpy()
                mask_logits = merged.cpu().numpy()
                iou, multi, obj = heads[0].kept_iou, heads[0].multimask_ious, heads[0].object_prob  # first [SEG]
        return ChainOutput(
            text=self._decode_text(gen_ids), seg_emitted=n_seg > 0, stats=stats, mask=mask, alt_mask=alt,
            mask_logits=mask_logits, seg_pred_iou=iou,
            extra={"x_decode_mode": "single-pass", "x_seg_decoded": mask is not None, "x_seg_object_prob": obj,
                   "seg_multimask_ious": multi, "x_seg_masks_decoded": 0 if mask is None else len(maps)},
        )

    def _decode_one(self, tid: int) -> str:
        return self.tok.decode([int(tid)], skip_special_tokens=False)

    def _decode_text(self, gen_ids: Sequence[int]) -> str:
        ids = list(gen_ids)
        stops = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")}
        while ids and ids[-1] in stops:
            ids = ids[:-1]
        return self.tok.decode(ids, skip_special_tokens=False)

    def recover(self) -> None:
        self.torch.cuda.empty_cache()


def _inject_language_embd(runner: Any, sam_states: Dict[str, Any], language_embd: Any) -> tuple:
    """``SAM2TrainRunner.inject_language_embd`` (sam2_train.py L84-122), also returning IoU and object logits.

    Upstream keeps only ``low_res_masks`` from ``_forward_sam_heads``, whose
    return tuple is (low_res_multimasks, high_res_multimasks, ious,
    low_res_masks, high_res_masks, obj_ptr, object_score_logits)
    (``architectures/sam2_base.py`` L271-279). ``low_res_masks`` is the
    argmax-IoU candidate and ``ious`` is ``[1, M]`` for all M candidates; use
    :func:`sam2_kept_iou` to read the kept mask's IoU.
    """
    import torch

    high_res_features = [
        x.permute(1, 2, 0).view(x.size(1), x.size(2), *s).contiguous()
        for x, s in zip(sam_states["current_vision_feats"][:-1], sam_states["feat_sizes"][:-1])
    ]
    b = sam_states["current_vision_feats"][-1].size(1)
    c = runner.hidden_dim
    h, w = sam_states["feat_sizes"][-1]
    if not runner.sam2_model.directly_add_no_mem_embed:
        raise NotImplementedError("directly add no memory embedding is not implemented")
    pix_feat = sam_states["current_vision_feats"][-1]
    pix_feat_with_mem = pix_feat + runner.sam2_model.no_mem_embed.to(pix_feat.device)
    pix_feat_with_mem = pix_feat_with_mem.permute(1, 2, 0).view(b, c, h, w).contiguous()
    with torch.autocast(device_type="cuda", dtype=runner.torch_dtype):
        _, _, ious, low_res_masks, _, _, object_score_logits = runner.sam2_model._forward_sam_heads(
            backbone_features=pix_feat_with_mem, point_inputs=None, mask_inputs=None,
            high_res_features=high_res_features,
            multimask_output=runner.sam2_model._use_multimask(is_init_cond_frame=True, point_inputs=None),
            language_embd=language_embd,
        )
    return low_res_masks, ious, object_score_logits


# --------------------------------------------------------------------------- dry-run backend


class DryCitrusV:
    """No model: synthetic chains in Citrus-V's conventions (256x256 masks, ``[SEG]``-at-end edge case)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stub = DryRunModel(seed=args.gen_seed, top_k=args.logprob_top_k, text_format="seg_token",
                                out_hw=(MASK_HW, MASK_HW), fail_prob=args.dry_run_fail_prob, no_answer_prob=0.15)
        self.vocab = StubVocab(seg_token=SEG_TOKEN, eos_token="<|im_end|>")

    def prepare(self, item: Item, image_path: Path, instruction_text: str) -> Dict[str, Any]:
        from PIL import Image

        with Image.open(image_path) as im:
            img = im.convert("RGB")
        h, w = check_image(img)
        llm_hw = qwen_smart_resize(h, w, max_pixels=self.args.max_pixels,
                                   min_pixels=self.args.min_pixels or 4 * 28 * 28)
        small = img.resize((llm_hw[1], llm_hw[0]))
        lanczos = getattr(Image, "Resampling", Image).LANCZOS
        if small.resize((1024, 1024), lanczos).size != (1024, 1024):  # DirectResize(1024) of the resized image
            raise RuntimeError("SAM2 input shape")
        return {"content": user_content(instruction_text), "llm_hw": llm_hw}

    def chain(self, prep: Dict[str, Any], item: Item, sample_idx: int) -> ChainOutput:
        args = self.args
        if args.decode_mode == "official" and sample_idx > 0:
            raise ValueError("--decode-mode official supports the greedy chain only")
        self.stub.maybe_fail(item, sample_idx)
        gen = self.stub.generate(item, sample_idx)
        rng = self.stub.rng(item["item_id"], sample_idx, "citrus")
        truncated = False
        if gen.emitted:
            text = "The segmentation result is [SEG]."
            truncated = rng.random() < 0.05  # max_tokens hit right after [SEG]: no hidden state for it
            if truncated:
                text = "The segmentation result is [SEG]"
        else:
            text = "The image shows " + str(item.get("supercategory") or "a structure") + "."
        ids, pieces = self.vocab.encode(text, add_eos=not truncated)
        stats = step_stats_numpy(stub_step_logits(rng, ids, self.vocab), ids, self.vocab.SEG,
                                 k=args.logprob_top_k, decode=self.vocab.decode_one)
        n_seg = len(stats.seg_steps())
        decodable = n_seg > 0 and not (truncated and ids[-1] == self.vocab.SEG)
        mask = alt = logits = None
        iou = obj = multi = None
        if decodable:
            seg = self.stub.segment(item, sample_idx)  # M candidates, as SAM2's multimask output
            best, _ = seg.best()
            iou, multi = sam2_kept_iou(seg.iou_predictions)
            logits = stub_mask_logits(rng, best)
            if logits.shape != (MASK_HW, MASK_HW):
                logits = upsample_bilinear(logits, (MASK_HW, MASK_HW))
            mask = threshold_logits(logits, args.mask_threshold)
            alt = None if args.alt_threshold is None else threshold_logits(logits, args.alt_threshold)
            obj = float(rng.uniform(0.2, 1.0))
        stats_out = None if args.decode_mode == "official" else stats
        text_out = "".join(pieces if truncated else pieces[:-1])
        return ChainOutput(
            text=text_out, seg_emitted=n_seg > 0, stats=stats_out, mask=mask, alt_mask=alt,
            mask_logits=None if args.decode_mode == "official" else logits,
            seg_pred_iou=None if args.decode_mode == "official" else iou,
            extra={"x_decode_mode": args.decode_mode, "x_seg_decoded": mask is not None,
                   "x_seg_object_prob": None if args.decode_mode == "official" else obj,
                   "seg_multimask_ious": None if args.decode_mode == "official" else multi,
                   "x_seg_masks_decoded": 0 if mask is None else 1},
        )

    def recover(self) -> None:
        pass


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m inference.citrus_v.run", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    add_seg_args(ap, template_default="mecovqa", max_new_tokens_default=1024,  # inference.py L157
                 alt_threshold_default=None, native_threshold=0.5)
    m = ap.add_argument_group("Citrus-V")
    m.add_argument("--model-path", default=HF_REPO,
                   help=f"HF id or local dir (default {HF_REPO}, fetched from HF at {HF_REVISION[:7]})")
    m.add_argument("--citrus-repo", default=os.environ.get("CITRUS_V_REPO"),
                   help=f"checkout of {UPSTREAM_REPO} at {UPSTREAM_COMMIT[:7]}, pip-installed with -e (env CITRUS_V_REPO)")
    m.add_argument("--max-pixels", type=int, default=int(OFFICIAL_ENV["MAX_PIXELS"]),
                   help="MAX_PIXELS for the LLM image (default 65535 as the official inference; training used 1003520)")
    m.add_argument("--min-pixels", type=int, default=None, help="MIN_PIXELS (default: qwen-vl-utils default; training used 200704)")
    m.add_argument("--decode-mode", default="single-pass", choices=["single-pass", "official"],
                   help="single-pass (default, needed for K>0) or the official two-pass engine call (greedy only)")
    m.add_argument("--multi-seg", default="union", choices=["union", "first"],
                   help="several [SEG] tokens: union of their masks (upstream returns all; default) or the first")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    normalise_thresholds(args)
    if args.decode_mode == "official" and (args.k_samples > 0 or args.no_greedy):
        raise SystemExit("--decode-mode official runs the greedy chain only (use --k-samples 0)")
    backend: Any = DryCitrusV(args) if args.dry_run else CitrusVBackend(args)
    notes = (
        "CONDITIONAL BASELINE: Citrus-V's segmentation training data are undocumented; U-MRG contamination unknown. "
        f"Official ms-swift PtEngine path ({UPSTREAM_REPO}@{UPSTREAM_COMMIT}, projects/inference.py), "
        f"decode mode {args.decode_mode}, MAX_PIXELS={args.max_pixels}. Masks are SAM2 low-res 256x256 logits at "
        f"sigmoid > {args.mask_threshold:g}, multiple [SEG] -> {args.multi_seg}."
    )
    if args.dry_run:
        notes += " DRY RUN: synthetic outputs, no model loaded."
    spec = AdapterSpec(
        model=MODEL,
        weights={"model": f"{HF_REPO}@{HF_REVISION}" if args.model_path == HF_REPO else args.model_path,
                 "precision": "bf16 (config torch_dtype)"},
        upstream={"repo": UPSTREAM_REPO, "commit": UPSTREAM_COMMIT, "entry": "projects/inference.py",
                  "generate": "architectures/citrus_v_transformers.py L487-563", "template": TEMPLATE},
        notes=notes,
        decoding_extra={"seg_token": SEG_TOKEN, "decode_mode": args.decode_mode, "max_pixels": args.max_pixels,
                        "min_pixels": args.min_pixels, "multi_seg": args.multi_seg},
        extra_meta={"x_seg_token": SEG_TOKEN, "x_conditional_baseline": "training data undocumented; contamination unknown"},
        code_files=[__file__],
    )
    return run_adapter(args, spec, backend)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
