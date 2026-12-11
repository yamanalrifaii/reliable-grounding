"""MedPLIB-7b-2e adapter (HF ``Huangxs/MedPLIB-7b-2e``) for the U-MRG-14K test split.

Mirrors the authors' pixel-grounding evaluation, ``model/eval/vqa_infer.py
--eval_seg`` (README "Pixel Grounding" command) at
ShawnHuang497/MedPLIB@5ab54bcd72140a5e4aade727d713a46760da49e7 (``@5ab54bc``
below; line numbers refer to that commit):

* DeepSpeed/NCCL init on one GPU (``vqa_infer.py`` L185), ``set_seed(42)``
  (L122-130, L186), bf16 (L218-223), the authors' argument defaults (L34-119,
  imported from upstream ``parse_args``), ``MedPLIBForCausalLM.from_pretrained``
  with ``test_only=True`` (L225-231), token ids / ``resize_token_embeddings``
  (L239-242), ``model.to(bf16, cuda)`` (L248-249);
* prompt: MeCoVQA-G format ``"<image>\\n<instruction>"`` with ``<im_start>``/
  ``<im_end>`` (``datasets/LazySupervisedDataset.py`` L89-120), the ``v1``
  conversation template (``vqa_infer.py`` L203; ``model/medplib/conversation.py``
  L275-285) built by upstream ``preprocess_v1`` (L124-232) and truncated after
  the last ``:`` token, id 29901, i.e. ``"ASSISTANT:"`` (``vqa_infer.py`` L523-525);
* images: ``cv2.imread`` -> RGB, SAM-Med2D input ``ResizeLongestSide(256)`` +
  normalise + centre pad, CLIP input ``ResizeLongestSide(336)`` + pad with the
  CLIP mean + ``CLIPImageProcessor`` (``LazySupervisedDataset.py`` L535-556,
  ``image_aspect_ratio='pad'``), cast to bf16 (``vqa_infer.py`` L513-518);
* decoding: an instrumented copy of ``MedPLIBForCausalLM.evaluate``
  (``model/MedPLIB.py`` L574-680): ``generate(..., output_hidden_states=True)``,
  last-layer hidden states concatenated over steps, ``text_hidden_fcs``, first
  ``<SEG>`` embedding, SAM-Med2D prompt encoder + mask decoder
  (``multimask_output=False``), ``postprocess_masks`` to the 840x840 frame.

Deliberate differences (each recorded in ``meta.json``):

1. ``seg_emitted`` is honest. Upstream (L642-644) silently decodes the hidden
   state at position -2 when no ``<SEG>`` was generated. We keep that fallback
   mask (so Dice is comparable with upstream) but write ``seg_emitted=false``
   and ``x_seg_fallback=true``.
2. Threshold: the recorded mask (``mask_path``, the one ``benchmark/score.py``
   and ``rgcal`` read) uses the upstream ``sigmoid > 0.1`` (``vqa_infer.py``
   L565) by default. The usual 0.5 is saved as the alternative mask
   (``--alt-threshold 0.5``, default; ``x_alt_mask_path``) for a sensitivity
   check. This is not a difference from upstream, only an extra output.
3. Off-by-one: at ``@5ab54bc`` ``evaluate`` builds the ``<SEG>`` position mask
   from ``output_ids`` with ``build_seg_token_mask`` (L622-625, L310-355),
   which is one position longer than the concatenated hidden states
   (prompt + n - 1), so ``last_hidden_state[seg_token_mask]`` cannot index it.
   We drop the last (always false) column, which reproduces the original
   release's mask (commit 3fc2b92, ``MedPLIB.py`` L567-581: 575 zeros +
   ``output_ids[:, 1:] == seg``). NOT VERIFIED ON A GPU.
4. Sampled chains ``1..K`` (upstream hard-codes ``do_sample=False``, L600).
5. Token statistics from the raw logits ``lm_head(final hidden state)`` of each
   step (exactly the forward's logits, ``medplib_moe_llama.py`` L388-389),
   untouched by temperature/top-p.
6. Router logits: the same ``wg`` modules as upstream's ``--return_gating_logit``
   hook (``vqa_infer.py`` L151-165), but accumulated over every forward call of
   one ``generate`` (upstream's ``HookTool`` keeps only the last call, i.e. one
   decode step).
7. Per-chain seeds (``chain_seed``) instead of one global seed, so resumed or
   sharded runs reproduce; this matters because DeepSpeed's MoE gate draws
   random numbers (``use_rts``).
8. ``--mm-vision-tower`` overrides the authors' absolute CLIP path baked into
   the released ``config.json`` (``mm_vision_tower``), instead of editing it.

Run ``python -m inference.medplib.run --help``; see ``inference/medplib/README.md``.
"""

from __future__ import annotations

import argparse
import copy
import logging
import math
import os
import socket
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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
    resize_longest_side_shape,
    run_adapter,
    sampling_from_args,
    step_stats_numpy,
    step_stats_torch,
    stub_mask_logits,
    stub_step_logits,
    threshold_logits,
    upsample_bilinear,
)

log = logging.getLogger("inference.medplib")

MODEL = "medplib-7b-2e"
HF_REPO = "Huangxs/MedPLIB-7b-2e"
HF_REVISION = "4720f90b5b38e18cf869c4d62815e5388bbc4e8d"  # HF main on 2026-11-04 (lastModified 2025-06-19)
UPSTREAM_REPO = "https://github.com/ShawnHuang497/MedPLIB"
UPSTREAM_COMMIT = "5ab54bcd72140a5e4aade727d713a46760da49e7"
CLIP_DEFAULT = "openai/clip-vit-large-patch14-336"  # config.json mm_vision_tower: clip-vit-large-patch14-336
SEG_TOKEN = "<SEG>"
COLON_TOKEN_ID = 29901  # LLaMA ":"; vqa_infer.py L523 truncates the prompt after its last occurrence
UPSTREAM_THRESHOLD = 0.1  # vqa_infer.py L565; the default --mask-threshold
ALT_THRESHOLD = 0.5  # the LISA/SAM convention, saved as the alternative mask
N_IMAGE_TOKENS = 576  # CLIP-L/14 at 336 px: (336 // 14) ** 2 (clip_encoder.py num_patches)

#: ``conv_vicuna_v1`` (``model/medplib/conversation.py`` L275-285), selected by
#: ``conv_templates['v1']`` in ``vqa_infer.py`` L203.
V1_SYSTEM = ("A chat between a curious user and an artificial intelligence assistant. "
             "The assistant gives helpful, detailed, and polite answers to the user's questions.")


def human_turn(instruction_text: str) -> str:
    """The MeCoVQA-G human message after ``preprocess_multimodal`` (LazySupervisedDataset.py L108-119).

    The dataset stores ``"<image>\\n<question>"``; preprocessing strips the
    placeholder, re-adds it in front and wraps it in ``<im_start>``/``<im_end>``
    (``use_mm_start_end=True``, vqa_infer.py L79).
    """
    value = ("<image>\n" + instruction_text).replace("<image>", "").strip()
    value = ("<image>\n" + value).strip()
    return value.replace("<image>", "<im_start><image><im_end>")


def build_prompt(instruction_text: str) -> str:
    """Exact prompt text fed to the model: the v1 conversation cut after ``"ASSISTANT:"``.

    ``SeparatorStyle.TWO`` (conversation.py L53-62): ``system + " " + "USER: " +
    human + " " + "ASSISTANT:"``. Upstream builds the whole conversation with
    the answer and cuts it after the last ``:`` token (vqa_infer.py L523-525),
    which leaves the same text; the real backend asserts this.
    """
    return f"{V1_SYSTEM} USER: {human_turn(instruction_text)} ASSISTANT:"


def router_stats(gate: np.ndarray, n_prompt: int, n_gen: int, seg_step: Optional[int]) -> Dict[str, Any]:
    """MoE routing signals from gate logits ``(L, n_prompt + n_gen - 1, E)`` of one ``generate``.

    Answer positions are the ``n_gen`` positions whose output is a generated
    token: the last prompt position and the fed-back generated tokens
    (``n_prompt - 1 ... n_prompt + n_gen - 2``), i.e. aligned with generation
    steps like the hidden state that feeds ``<SEG>``.

    Returns ``router_entropy`` (mean over MoE layers and answer positions of the
    entropy of ``softmax(gate)``, nats), ``x_router_expert_frac`` (fraction of
    top-1 assignments per expert), and the entropy and top-1 margin at the
    step that emitted the first ``<SEG>``.
    """
    gate = np.asarray(gate, dtype=np.float64)
    if gate.ndim != 3:
        raise ValueError(f"gate logits must be (layers, positions, experts), got {gate.shape}")
    expected = n_prompt + n_gen - 1
    if gate.shape[1] != expected:
        raise ValueError(f"gate logits cover {gate.shape[1]} positions, expected {expected} = prompt + generated - 1")
    ans = gate[:, n_prompt - 1: n_prompt - 1 + n_gen, :]
    z = ans - ans.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    ent = -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0), axis=-1)  # (L, n_gen)
    n_exp = gate.shape[2]
    top1 = ans.argmax(axis=-1)
    frac = [float((top1 == e).mean()) for e in range(n_exp)] if ans.size else [None] * n_exp
    out: Dict[str, Any] = {
        "router_entropy": float(ent.mean()) if ent.size else None,
        "x_router_expert_frac": frac,
        "x_router_seg_entropy": None,
        "x_router_seg_margin": None,
        "x_router_n_layers": int(gate.shape[0]),
        "x_router_n_prompt_positions": int(n_prompt),
    }
    if seg_step is not None and 0 <= seg_step < n_gen:
        ps = np.sort(p[:, seg_step, :], axis=-1)
        out["x_router_seg_entropy"] = float(ent[:, seg_step].mean())
        out["x_router_seg_margin"] = float((ps[:, -1] - ps[:, -2]).mean()) if n_exp > 1 else None
    return out


def router_array(gate: np.ndarray, n_prompt: int, n_gen: int, mode: str) -> np.ndarray:
    """What ``router_logits_path`` stores: ``answer`` -> (L, n_gen, E); ``all`` -> (L, prompt+n-1, E); float16."""
    gate = np.asarray(gate)
    if mode == "answer":
        gate = gate[:, n_prompt - 1: n_prompt - 1 + n_gen, :]
    return gate.astype(np.float16)


# --------------------------------------------------------------------------- real backend (GPU)


def _ensure_single_process_dist_env() -> None:
    """Let ``deepspeed.init_distributed`` work without the ``deepspeed`` launcher (single GPU).

    The launcher sets these; with ``python -m`` we set world size 1 ourselves.
    """
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" not in os.environ:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["MASTER_PORT"] = str(s.getsockname()[1])


def _import_upstream(repo: str) -> types.SimpleNamespace:
    """Import the MedPLIB modules from a checkout of ``UPSTREAM_COMMIT`` (repo root goes on sys.path)."""
    root = Path(repo).expanduser().resolve()
    if not (root / "model" / "MedPLIB.py").exists():
        raise SystemExit(f"--medplib-repo {root} is not a MedPLIB checkout (model/MedPLIB.py missing)")
    sys.path.insert(0, str(root))
    import importlib

    vqa_infer = importlib.import_module("model.eval.vqa_infer")  # parse_args (L34-119), set_seed (L122-130)
    lsd = importlib.import_module("datasets.LazySupervisedDataset")
    return types.SimpleNamespace(
        root=root,
        vqa_infer=vqa_infer,
        lsd=lsd,
        MedPLIBForCausalLM=importlib.import_module("model.MedPLIB").MedPLIBForCausalLM,
        conversation_lib=importlib.import_module("model.medplib.conversation"),
        ResizeLongestSide=importlib.import_module("model.segment_anything.utils.transforms").ResizeLongestSide,
    )


class RouterHooks:
    """Forward hooks on every MoE gate projection, accumulating all calls of one ``generate``.

    Module selection is upstream's ``get_gating_logit_by_hook`` (vqa_infer.py
    L157-165): every ``torch.nn.Linear`` whose qualified name contains ``wg``
    (DeepSpeed ``TopKGate.wg``, which casts itself to fp32 in place, so the
    hook survives). Upstream's ``HookTool`` (L151-155) overwrites ``fea`` on
    every call and therefore keeps only the last decode step.
    """

    def __init__(self, model: Any) -> None:
        import torch

        self.names: List[str] = []
        self.calls: List[List[Any]] = []
        for name, module in model.named_modules():
            if "wg" in name and isinstance(module, torch.nn.Linear):
                self.names.append(name)
                self.calls.append([])
                module.register_forward_hook(self._hook(len(self.calls) - 1))
        if not self.calls:
            raise RuntimeError("no MoE gate modules ('wg') found; was the model built with test_only=True?")
        log.info("router hooks on %d gate modules (%s ... %s)", len(self.names), self.names[0], self.names[-1])

    def _hook(self, idx: int) -> Any:
        def hook(module: Any, inputs: Any, output: Any) -> None:
            self.calls[idx].append(output.detach())
        return hook

    def reset(self) -> None:
        for c in self.calls:
            c.clear()

    def stacked(self) -> np.ndarray:
        """(layers, positions, experts) float32 on the host."""
        import torch

        per_layer = [torch.cat([t.reshape(-1, t.shape[-1]) for t in c], dim=0) for c in self.calls]
        return torch.stack(per_layer, dim=0).float().cpu().numpy()


class MedPLIBBackend:
    """The real model (CUDA, upstream code). Heavy imports happen here, never at module import."""

    def __init__(self, args: argparse.Namespace) -> None:
        require_model_env(["torch", "transformers", "deepspeed", "cv2"], "inference/medplib/README.md")
        import torch
        import transformers

        self.torch = torch
        self.args = args
        self.sampling = sampling_from_args(args)
        self.up = _import_upstream(args.medplib_repo)
        _ensure_single_process_dist_env()
        self.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
        torch.cuda.set_device(self.local_rank)
        import deepspeed

        deepspeed.init_distributed(dist_backend="nccl")  # vqa_infer.py L185 (MoE needs the expert-parallel group)
        self.up.vqa_infer.set_seed(42)  # vqa_infer.py L186 (also cudnn.deterministic)
        # The README "Pixel Grounding" command line; every other option keeps its upstream default.
        uargs = self.up.vqa_infer.parse_args([
            "--version", args.model_path, "--vision_tower", args.mm_vision_tower, "--answer_type", "open",
            "--vision_pretrained", args.sam_med2d_ckpt, "--eval_seg", "--moe_enable", "--region_fea_adapter",
            "--precision", "bf16", "--local_rank", str(self.local_rank),
        ])
        rev = hf_revision_kwargs(args.model_path, HF_REPO, HF_REVISION)  # load the commit meta.json records
        tok = transformers.AutoTokenizer.from_pretrained(  # vqa_infer.py L191-198
            args.model_path, cache_dir=None, model_max_length=uargs.model_max_length, padding_side="right",
            use_fast=False, legacy=True, **rev,
        )
        uargs.seg_token_idx = tok(SEG_TOKEN, add_special_tokens=False).input_ids[0]  # L199
        self.seg_idx = int(uargs.seg_token_idx)
        self.up.conversation_lib.default_conversation = self.up.conversation_lib.conv_templates["v1"]  # L203
        model_args = vars(uargs)  # L225-226
        model_args["test_only"] = True
        model_args["mm_vision_tower"] = args.mm_vision_tower  # ours: replaces the authors' absolute path in config.json
        dtype = torch.bfloat16
        load_kwargs: Dict[str, Any] = dict(torch_dtype=dtype, low_cpu_mem_usage=True, ignore_mismatched_sizes=True)
        self.quantized = args.load_8bit or args.load_4bit
        if self.quantized:
            load_kwargs.update(_quantization_kwargs(args, self.local_rank))
        model = self.up.MedPLIBForCausalLM.from_pretrained(args.model_path, **load_kwargs, **model_args,
                                                           **rev)  # L228-231
        model.config.eos_token_id = tok.eos_token_id  # L239-242
        model.config.bos_token_id = tok.bos_token_id
        model.config.pad_token_id = tok.pad_token_id
        model.resize_token_embeddings(len(tok))
        vision_tower = model.get_model().get_vision_tower()
        if not self.quantized:
            model.to(dtype=dtype, device=self.local_rank)  # L248-249
        else:
            _cast_unquantized_modules(model, dtype, self.local_rank)
        for p in model.parameters():  # L251-253
            p.requires_grad = False
        model.eval()  # L324
        self.model, self.tok, self.dtype = model, tok, dtype
        self.image_processor = vision_tower.image_processor
        # Dataset-free use of the upstream preprocessing: an instance without __init__ (which loads a JSON).
        ds = self.up.lsd.LazySupervisedDataset.__new__(self.up.lsd.LazySupervisedDataset)
        ds.sam_img_size = uargs.sam_img_size  # 256 (vqa_infer.py L49, L289)
        ds.clip_img_size = 336  # LazySupervisedDataset.py L415
        ds.transform = self.up.ResizeLongestSide(ds.sam_img_size)
        ds.transform_clip = self.up.ResizeLongestSide(ds.clip_img_size)
        self.ds = ds
        self.data_args = types.SimpleNamespace(is_multimodal=True, mm_use_im_start_end=uargs.use_mm_start_end,
                                               image_aspect_ratio=uargs.image_aspect_ratio)
        self.hooks = RouterHooks(model)
        self.n_moe_layers = len(self.hooks.names)

    # ---- per item

    def prepare(self, item: Item, image_path: Path, instruction_text: str) -> Dict[str, Any]:
        import cv2

        torch, up, tok = self.torch, self.up, self.tok
        # Text: LazySupervisedDataset.__getitem__ + collator + vqa_infer truncation.
        conv = [{"from": "human", "value": "<image>\n" + instruction_text}, {"from": "gpt", "value": SEG_TOKEN}]
        sources = up.lsd.preprocess_multimodal(copy.deepcopy([conv]), self.data_args)  # L558-560
        dd = up.lsd.preprocess(sources, tok, has_image=True)  # -> preprocess_v1 (L124-232)
        conversation = dd["conversations"][0]
        expected = build_prompt(instruction_text)
        if not conversation.startswith(expected):
            raise RuntimeError(f"prompt mismatch with upstream:\n  upstream: {conversation!r}\n  ours:     {expected!r}")
        ids = dd["input_ids"][0][: tok.model_max_length]  # DataCollatorForSupervisedDataset.py L22
        attn = ids.ne(tok.pad_token_id)  # collator L27
        colon = (ids == COLON_TOKEN_ID).nonzero(as_tuple=True)[0]
        if colon.numel() == 0:
            raise RuntimeError("no ':' token in the tokenized conversation")
        cut = int(colon[-1]) + 1  # vqa_infer.py L523-525
        ids, attn = ids[:cut], attn[:cut]
        # Image: LazySupervisedDataset.py L537-556.
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ds = self.ds
        image_resize = ds.transform.apply_image(image_rgb)
        resize = image_resize.shape[:2]
        image_sam = ds.preprocess(torch.from_numpy(image_resize).permute(2, 0, 1).contiguous(), ds.sam_img_size)
        image_clip = ds.transform_clip.apply_image(image_rgb)
        image_clip = ds.preprocess(torch.from_numpy(image_clip).permute(2, 0, 1).contiguous(), ds.clip_img_size,
                                   normalize=False)
        if self.data_args.image_aspect_ratio != "pad":
            raise RuntimeError("upstream default image_aspect_ratio='pad' expected")
        image_clip = self.image_processor.preprocess(image_clip, return_tensors="pt")["pixel_values"][0]
        dev = self.local_rank
        return {
            "input_ids": ids.unsqueeze(0).cuda(dev),
            "attention_mask": attn.unsqueeze(0).cuda(dev),
            "images": image_sam.unsqueeze(0).cuda(dev).to(self.dtype),  # vqa_infer.py L516-518
            "images_clip": image_clip.unsqueeze(0).cuda(dev).to(self.dtype),
            "resize": tuple(resize),
            "original_size": tuple(image_rgb.shape[:2]),  # = GT mask shape (label_list in upstream)
            "image_embeddings": None,
        }

    def _visual_embs(self, prep: Dict[str, Any]) -> Any:
        if prep["image_embeddings"] is None:  # identical for every chain of an item; computed once
            prep["image_embeddings"] = self.model.get_visual_embs(prep["images"])  # MedPLIB.py L274-285, L648
        return prep["image_embeddings"]

    def chain(self, prep: Dict[str, Any], item: Item, sample_idx: int) -> ChainOutput:
        torch, model, args = self.torch, self.model, self.args
        seed = chain_seed(args.gen_seed, item["item_id"], sample_idx)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        gen_kwargs = {"do_sample": False} if sample_idx == 0 else self.sampling.hf_kwargs(sample_idx)  # L600
        self.hooks.reset()
        with torch.no_grad():
            outputs = model.generate(  # MedPLIB.py L592-606 (+ our sampling kwargs)
                images=prep["images_clip"], input_ids=prep["input_ids"], region_masks=[],
                valid_region_masks_bool=[], mask_images=[], image_token_types=[["image"]],
                max_new_tokens=args.max_new_tokens, num_beams=1, output_hidden_states=True,
                return_dict_in_generate=True, use_cache=True, attention_mask=prep["attention_mask"], **gen_kwargs,
            )
            steps = outputs.hidden_states
            last = torch.cat([steps[i][-1] for i in range(len(steps))], dim=1)  # L608-610, (1, P+n-1, 4096)
            output_ids = outputs.sequences  # L613
            n_in = prep["input_ids"].shape[1]
            gen_ids = output_ids[0, n_in:].tolist()
            n_gen = len(gen_ids)
            n_prompt = int(steps[0][-1].shape[1])
            # Raw next-token logits per step = the forward's logits (medplib_moe_llama.py L388-389).
            step_logits = [model.lm_head(steps[t][-1][:, -1, :]).float()[0] for t in range(n_gen)]
            stats = step_stats_torch(step_logits, gen_ids, self.seg_idx, k=args.logprob_top_k,
                                     decode=self._decode_one)
            gate = self.hooks.stacked()
            # <SEG> positions: upstream mask (L622-625), cut to the hidden-state length (difference 3 above).
            seg_mask = model.build_seg_token_mask(output_ids, image_token_lengths=[[]])
            if bool(seg_mask[:, last.shape[1]:].any()):
                raise RuntimeError("unexpected <SEG> position beyond the hidden states")
            seg_mask = seg_mask[:, : last.shape[1]]
            hidden = torch.stack([model.model.text_hidden_fcs[0](last)], dim=-1).sum(dim=-1)  # L627-635
            pred_embeddings = hidden[seg_mask]  # L637
            n_seg = sum(1 for t in gen_ids if t == self.seg_idx)
            fallback = pred_embeddings.shape[0] == 0
            if pred_embeddings.shape[0] > 1:  # L639-641: first <SEG> only
                pred_embeddings = pred_embeddings[:1, :]
            elif fallback:  # L642-644: hidden state at position -2 when no <SEG> was generated
                pred_embeddings = hidden[:1, -2:-1, :].squeeze(1)
            image_embeddings = self._visual_embs(prep)
            vm = model.model.visual_model
            sparse, dense = vm.prompt_encoder(points=None, boxes=None, masks=None,
                                              text_embeds=pred_embeddings[0].unsqueeze(0).unsqueeze(1))  # L657-662
            sparse = sparse.to(pred_embeddings[0].dtype)  # L664
            low_res, iou_pred = vm.mask_decoder(  # L665-671
                image_embeddings=image_embeddings[0].unsqueeze(0), image_pe=vm.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False,
            )
            pred = model.postprocess_masks(low_res, input_size=prep["resize"],
                                           original_size=prep["original_size"])[:, 0]  # L673-678, (1, H, W)
            prob = torch.sigmoid(pred[0])  # same dtype path as vqa_infer.py L565
            mask = (prob > args.mask_threshold).cpu().numpy()
            alt = None if args.alt_threshold is None else (prob > args.alt_threshold).cpu().numpy()
            mask_logits = pred[0].float().cpu().numpy()
        text = self._decode_text(gen_ids)
        seg_step = stats.seg_steps()[0] if n_seg else None
        extra: Dict[str, Any] = {"x_seg_fallback": bool(fallback)}
        extra.update(router_stats(gate, n_prompt, n_gen, seg_step))
        aux = {}
        if args.router_save != "none":
            aux["router_logits_path"] = ("router", router_array(gate, n_prompt, n_gen, args.router_save))
        return ChainOutput(
            text=text, seg_emitted=n_seg > 0, stats=stats, mask=mask, alt_mask=alt, mask_logits=mask_logits,
            seg_pred_iou=float(iou_pred.reshape(-1)[0].float()), extra=extra, aux=aux,
        )

    def _decode_one(self, tid: int) -> str:
        return self.tok.convert_ids_to_tokens(int(tid)).replace("▁", " ")

    def _decode_text(self, gen_ids: Sequence[int]) -> str:
        ids = list(gen_ids)
        if ids and ids[-1] == self.tok.eos_token_id:
            ids = ids[:-1]
        return self.tok.decode(ids, skip_special_tokens=False).strip()

    def recover(self) -> None:
        self.hooks.reset()
        self.torch.cuda.empty_cache()


def _quantization_kwargs(args: argparse.Namespace, local_rank: int) -> Dict[str, Any]:
    """EXPERIMENTAL, UNTESTED: bitsandbytes 8-/4-bit loading (baselines_compute.md section 3.1).

    Edits relative to upstream: (1) keep the MoE router ``wg`` unquantized
    (DeepSpeed ``TopKGate`` calls ``self.wg.float()``), (2) restate ``lm_head``
    because a user skip list replaces the default one in transformers 4.31,
    (3) keep SAM-Med2D, CLIP, the projector, the ``<SEG>`` projector and the
    region adapter in bf16, (4) no ``model.to(...)`` (4.31 raises on quantized
    models; the device map pins everything to this GPU), (5) the DeepSpeed init
    stays, (6) bf16 compute dtype for 4-bit.
    """
    import torch
    from transformers import BitsAndBytesConfig

    skip = ["wg", "lm_head", "visual_model", "vision_tower", "mm_projector", "text_hidden_fcs", "region_fea_adapter"]
    if args.load_8bit:
        qcfg = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
    else:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, llm_int8_skip_modules=skip)
    return {"quantization_config": qcfg, "device_map": {"": local_rank}}


def _cast_unquantized_modules(model: Any, dtype: Any, device: int) -> None:
    """EXPERIMENTAL: bf16 + this GPU for the modules kept out of quantization (instead of ``model.to``)."""
    inner = model.get_model()
    for name in ("visual_model", "mm_projector", "text_hidden_fcs", "region_fea_adapter"):
        module = getattr(inner, name, None)
        if module is not None:
            module.to(device=device, dtype=dtype)
    inner.get_vision_tower().to(device=device, dtype=dtype)


# --------------------------------------------------------------------------- dry-run backend


class DryMedPLIB:
    """No model: synthetic chains that follow MedPLIB's conventions.

    Exercises prompt building, image loading and resize shapes, ``<SEG>``
    accounting (bare ``<SEG>`` answers as in MeCoVQA-G, occasional repeats, the
    hidden-state fallback mask when no ``<SEG>`` is generated), token
    statistics from full logits, both thresholds, router statistics and the
    ``.npy`` side file.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stub = DryRunModel(seed=args.gen_seed, top_k=args.logprob_top_k, text_format="seg_token_angle",
                                out_hw=(64, 64), fail_prob=args.dry_run_fail_prob, no_answer_prob=0.15)
        self.vocab = StubVocab(seg_token=SEG_TOKEN, eos_token="</s>")

    def prepare(self, item: Item, image_path: Path, instruction_text: str) -> Dict[str, Any]:
        from PIL import Image

        with Image.open(image_path) as im:
            img = im.convert("RGB")
        h, w = check_image(img)
        sam_hw = resize_longest_side_shape(h, w, 256)
        clip_hw = resize_longest_side_shape(h, w, 336)
        if img.resize(sam_hw[::-1]).size != sam_hw[::-1] or clip_hw != (336, 336):
            raise RuntimeError("resize shapes")
        prompt = build_prompt(instruction_text)
        n_prompt = len(self.vocab.encode(prompt, add_eos=False)[0]) - 1 + N_IMAGE_TOKENS  # image token -> 576
        return {"prompt": prompt, "n_prompt": n_prompt, "original_size": (h, w)}

    def chain(self, prep: Dict[str, Any], item: Item, sample_idx: int) -> ChainOutput:
        args = self.args
        self.stub.maybe_fail(item, sample_idx)
        gen = self.stub.generate(item, sample_idx)
        rng = self.stub.rng(item["item_id"], sample_idx, "medplib")
        if gen.emitted:
            text = SEG_TOKEN * (2 if rng.random() < 0.1 else 1)  # MeCoVQA-G answers are a bare "<SEG>"
        else:
            text = "The image shows " + str(item.get("supercategory") or "a structure") + "."
        ids, pieces = self.vocab.encode(text)
        logits = stub_step_logits(rng, ids, self.vocab)
        stats = step_stats_numpy(logits, ids, self.vocab.SEG, k=args.logprob_top_k, decode=self.vocab.decode_one)
        n_seg = len(stats.seg_steps())
        seg = self.stub.segment(item, sample_idx)  # SAM-Med2D low-res masks are 64x64 at 256 px input
        best, iou = seg.best()
        logits_840 = upsample_bilinear(stub_mask_logits(rng, best), prep["original_size"])
        mask = threshold_logits(logits_840, args.mask_threshold)
        alt = None if args.alt_threshold is None else threshold_logits(logits_840, args.alt_threshold)
        n_gen = len(ids)
        gate = rng.normal(0.0, 1.0, size=(32, prep["n_prompt"] + n_gen - 1, 2)).astype(np.float32)
        seg_step = stats.seg_steps()[0] if n_seg else None
        extra: Dict[str, Any] = {"x_seg_fallback": n_seg == 0}
        extra.update(router_stats(gate, prep["n_prompt"], n_gen, seg_step))
        aux = {}
        if args.router_save != "none":
            aux["router_logits_path"] = ("router", router_array(gate, prep["n_prompt"], n_gen, args.router_save))
        return ChainOutput(text="".join(pieces[:-1]), seg_emitted=n_seg > 0, stats=stats, mask=mask, alt_mask=alt,
                           mask_logits=logits_840, seg_pred_iou=iou, extra=extra, aux=aux)

    def recover(self) -> None:
        pass


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m inference.medplib.run", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    add_seg_args(ap, template_default="mecovqa", max_new_tokens_default=1024,  # vqa_infer.py L534
                 alt_threshold_default=ALT_THRESHOLD, native_threshold=UPSTREAM_THRESHOLD,
                 mask_threshold_default=UPSTREAM_THRESHOLD)
    m = ap.add_argument_group("MedPLIB")
    m.add_argument("--model-path", default=HF_REPO, help=f"HF id or local dir of the checkpoint (default {HF_REPO})")
    m.add_argument("--medplib-repo", default=os.environ.get("MEDPLIB_REPO"),
                   help=f"checkout of {UPSTREAM_REPO} at {UPSTREAM_COMMIT[:7]} (env MEDPLIB_REPO)")
    m.add_argument("--mm-vision-tower", default=CLIP_DEFAULT,
                   help=f"CLIP-L/14-336 (HF id or dir); replaces the authors' path in config.json (default {CLIP_DEFAULT})")
    m.add_argument("--sam-med2d-ckpt", default=os.environ.get("SAM_MED2D_CKPT"),
                   help="sam-med2d_b.pth (upstream --vision_pretrained; env SAM_MED2D_CKPT)")
    m.add_argument("--router-save", default="answer", choices=["answer", "all", "none"],
                   help="router logits saved per record: answer positions (default), all positions, or none")
    m.add_argument("--load-8bit", action="store_true", help="EXPERIMENTAL, UNTESTED: bitsandbytes LLM.int8 experts")
    m.add_argument("--load-4bit", action="store_true", help="EXPERIMENTAL, UNTESTED: bitsandbytes NF4 experts")
    m.add_argument("--local_rank", "--local-rank", dest="local_rank", type=int, default=0,
                   help="set by the deepspeed launcher")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    normalise_thresholds(args)
    if args.load_8bit and args.load_4bit:
        raise SystemExit("--load-8bit and --load-4bit are exclusive")
    quant = "bnb-int8" if args.load_8bit else "bnb-nf4" if args.load_4bit else None
    model = MODEL + ("-8bit" if args.load_8bit else "-4bit" if args.load_4bit else "")
    if args.dry_run:
        backend: Any = DryMedPLIB(args)
    else:
        missing = [flag for flag, v in (("--medplib-repo", args.medplib_repo), ("--sam-med2d-ckpt", args.sam_med2d_ckpt)) if not v]
        if missing:
            raise SystemExit(f"real runs need {', '.join(missing)} (see inference/medplib/README.md)")
        backend = MedPLIBBackend(args)
    weights = {
        "model": f"{HF_REPO}@{HF_REVISION}" if args.model_path == HF_REPO else args.model_path,
        "hf_revision_expected": HF_REVISION, "clip": args.mm_vision_tower,
        "sam_med2d_ckpt": None if args.dry_run else os.path.basename(str(args.sam_med2d_ckpt)),
        "precision": "bf16", "quantization": quant,
    }
    notes = (
        "MedPLIB-7b-2e via an instrumented copy of MedPLIBForCausalLM.evaluate (vqa_infer.py --eval_seg path, "
        f"{UPSTREAM_REPO}@{UPSTREAM_COMMIT}). seg_emitted is honest: when no <SEG> is generated the upstream "
        "fallback mask (hidden state at position -2) is kept and x_seg_fallback=true. Main mask at "
        f"--mask-threshold={args.mask_threshold:g} (upstream vqa_infer.py L565: {UPSTREAM_THRESHOLD:g}"
        f"{'' if math.isclose(args.mask_threshold, UPSTREAM_THRESHOLD) else '; NOT the upstream rule'}); "
        f"alternative mask under x_alt_mask_path at {'none' if args.alt_threshold is None else format(args.alt_threshold, 'g')}. "
        "Token signals from raw lm_head logits; router logits accumulated over all forward calls."
    )
    if quant:
        notes += f" QUANTIZED ({quant}): experimental, untested path; not the released bf16 model."
    if args.dry_run:
        notes += " DRY RUN: synthetic outputs, no model loaded."
    spec = AdapterSpec(
        model=model, weights=weights,
        upstream={"repo": UPSTREAM_REPO, "commit": UPSTREAM_COMMIT, "entry": "model/eval/vqa_infer.py --eval_seg",
                  "evaluate": "model/MedPLIB.py L574-680"},
        notes=notes,
        decoding_extra={"router_save": args.router_save, "seg_token": SEG_TOKEN, "quantization": quant},
        extra_meta={"x_seg_token": SEG_TOKEN, "x_upstream_threshold": UPSTREAM_THRESHOLD},
        code_files=[__file__],
    )
    return run_adapter(args, spec, backend)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
