"""LISA-7B-v1 adapter (HF ``xinlai/LISA-7B-v1``) for the U-MRG-14K test split.

Mirrors LISA's single-image inference, ``chat.py`` with ``LISAForCausalLM.evaluate``,
at JIA-Lab-research/LISA@3cb2d4301f1af4691bd4f3938335ef06e76f155a (the repo
formerly at dvlab-research/LISA; ``@3cb2d43`` below):

* tokenizer and ``[SEG]`` id (``chat.py`` L71-79), bf16 loading with the CLIP
  ViT-L/14 (224 px) tower, ``initialize_vision_modules`` and ``.bfloat16().cuda()``
  (L82-150), SAM ``ResizeLongestSide(1024)`` (L150);
* prompt: the ``llava_v1`` conversation (``chat.py`` L155-168;
  ``model/llava/conversation.py`` L355-365) with ``<im_start><image><im_end>``.
  The instruction defaults to LISA's own ReasonSeg evaluation prompt for
  sentence queries, ``"<image>\\n {query} Please output segmentation mask."``
  (``utils/dataset.py`` ``ValDataset`` L394-399);
* images: ``cv2.imread`` -> RGB, ``CLIPImageProcessor`` on the full image,
  SAM input ``ResizeLongestSide(1024)`` + normalise + bottom-right pad
  (``chat.py`` L49-63, L175-206);
* decoding: an instrumented copy of ``LISAForCausalLM.evaluate``
  (``model/LISA.py`` L345-427): ``generate(..., output_hidden_states=True)``
  without a KV cache (the config sets ``use_cache=False``, ``LISA.py`` L112,
  so the last step's hidden states span the whole sequence), the 255-position
  image hack for the ``[SEG]`` mask (L367-375), ``text_hidden_fcs``, SAM ViT-H
  prompt encoder + mask decoder (``multimask_output=False``),
  ``postprocess_masks`` to the original 840x840 size, and ``mask = logits > 0``
  (``chat.py`` L230-231), i.e. sigmoid > 0.5.

Behaviour kept from upstream: without a generated ``[SEG]`` there is no mask
(``chat.py`` skips empty ``pred_masks``); with several, ``chat.py`` saves the
first (``--multi-seg union`` merges them instead). Differences: sampled chains
``1..K``, per-chain seeds, token statistics from the raw logits
``lm_head(final hidden state)`` of every step (``llava_llama.py`` L104-105),
and the decoder's IoU prediction is kept instead of discarded.

Run ``python -m inference.lisa.run --help``; see ``inference/lisa/README.md``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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

log = logging.getLogger("inference.lisa")

MODEL = "lisa-7b-v1"
HF_REPO = "xinlai/LISA-7B-v1"
HF_REVISION = "43c754eef75871fcc11c84d3930a402f7b0a754f"  # HF main on 2026-11-04 (lastModified 2023-08-23)
UPSTREAM_REPO = "https://github.com/JIA-Lab-research/LISA"  # formerly dvlab-research/LISA
UPSTREAM_COMMIT = "3cb2d4301f1af4691bd4f3938335ef06e76f155a"
VISION_TOWER_DEFAULT = "openai/clip-vit-large-patch14"  # chat.py L33-35; config.json mm_vision_tower
SEG_TOKEN = "[SEG]"
IMAGE_TOKEN_HACK = 255  # LISA.py L368-375: 256 CLIP-224 patch tokens replace one <image> token
SAM_SIZE = 1024  # chat.py L30 --image_size

#: ``conv_llava_v1`` (``model/llava/conversation.py`` L355-365), chat.py ``--conv_type llava_v1``.
LLAVA_V1_SYSTEM = ("A chat between a curious human and an artificial intelligence assistant. "
                   "The assistant gives helpful, detailed, and polite answers to the human's questions.")


def human_turn(instruction_text: str) -> str:
    """``ValDataset`` human message, ``"<image>\\n " + instruction``, with ``<im_start>``/``<im_end>``.

    ``utils/dataset.py`` L394-399 writes ``DEFAULT_IMAGE_TOKEN + "\\n {} Please
    output segmentation mask."``; the collate function (and ``chat.py``
    L160-164) wraps the image token when ``use_mm_start_end`` is set.
    """
    return ("<image>\n " + instruction_text).replace("<image>", "<im_start><image><im_end>")


def build_prompt(instruction_text: str) -> str:
    """``conv.get_prompt()`` after appending the human turn and an empty assistant turn (chat.py L166-168)."""
    return f"{LLAVA_V1_SYSTEM} USER: {human_turn(instruction_text)} ASSISTANT:"


# --------------------------------------------------------------------------- real backend (GPU)


def _import_upstream(repo: str) -> types.SimpleNamespace:
    root = Path(repo).expanduser().resolve()
    if not (root / "model" / "LISA.py").exists() or not (root / "chat.py").exists():
        raise SystemExit(f"--lisa-repo {root} is not a LISA checkout (model/LISA.py or chat.py missing)")
    sys.path.insert(0, str(root))
    import importlib

    chat = importlib.import_module("chat")  # preprocess() L49-63; main() is not run
    return types.SimpleNamespace(
        root=root, chat=chat,
        LISAForCausalLM=importlib.import_module("model.LISA").LISAForCausalLM,
        conversation_lib=importlib.import_module("model.llava.conversation"),
        tokenizer_image_token=importlib.import_module("model.llava.mm_utils").tokenizer_image_token,
        ResizeLongestSide=importlib.import_module("model.segment_anything.utils.transforms").ResizeLongestSide,
        utils=importlib.import_module("utils.utils"),
    )


class LISABackend:
    """The real model (CUDA, upstream code). Heavy imports happen here, never at module import."""

    def __init__(self, args: argparse.Namespace) -> None:
        require_model_env(["torch", "transformers", "cv2"], "inference/lisa/README.md")
        import torch
        from transformers import AutoTokenizer, BitsAndBytesConfig, CLIPImageProcessor

        self.torch, self.args = torch, args
        self.sampling = sampling_from_args(args)
        self.up = up = _import_upstream(args.lisa_repo)
        rev = hf_revision_kwargs(args.model_path, HF_REPO, HF_REVISION)  # load the commit meta.json records
        tok = AutoTokenizer.from_pretrained(  # chat.py L71-79
            args.model_path, cache_dir=None, model_max_length=512, padding_side="right", use_fast=False, **rev)
        tok.pad_token = tok.unk_token
        self.seg_idx = int(tok(SEG_TOKEN, add_special_tokens=False).input_ids[0])
        dtype = {"bf16": torch.bfloat16, "fp16": torch.half, "fp32": torch.float32}[args.precision]
        kwargs: Dict[str, Any] = {"torch_dtype": dtype}
        if args.load_in_4bit:  # chat.py L89-102 (upstream option; untested here)
            kwargs.update({"torch_dtype": torch.half, "load_in_4bit": True, "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4", llm_int8_skip_modules=["visual_model"])})
        elif args.load_in_8bit:  # chat.py L103-112 (upstream option; untested here)
            kwargs.update({"torch_dtype": torch.half, "quantization_config": BitsAndBytesConfig(
                llm_int8_skip_modules=["visual_model"], load_in_8bit=True)})
        model = up.LISAForCausalLM.from_pretrained(  # chat.py L114-116
            args.model_path, low_cpu_mem_usage=True, vision_tower=args.vision_tower, seg_token_idx=self.seg_idx,
            **kwargs, **rev)
        model.config.eos_token_id = tok.eos_token_id  # L118-120 (also refreshes the generation config)
        model.config.bos_token_id = tok.bos_token_id
        model.config.pad_token_id = tok.pad_token_id
        model.get_model().initialize_vision_modules(model.get_model().config)  # L122-124
        vision_tower = model.get_model().get_vision_tower()
        vision_tower.to(dtype=dtype)
        if args.precision == "bf16":  # L126-127
            model = model.bfloat16().cuda()
        elif args.precision == "fp32":  # L143-144
            model = model.float().cuda()
        elif not (args.load_in_4bit or args.load_in_8bit):
            raise SystemExit("--precision fp16 without quantization uses DeepSpeed kernel injection upstream; not supported")
        vision_tower = model.get_model().get_vision_tower()  # L146-147
        vision_tower.to(device=args.local_rank)
        self.clip_image_processor = CLIPImageProcessor.from_pretrained(model.config.vision_tower)  # L149
        self.transform = up.ResizeLongestSide(SAM_SIZE)  # L150
        model.eval()  # L152
        self.model, self.tok, self.dtype = model, tok, dtype

    def prepare(self, item: Item, image_path: Path, instruction_text: str) -> Dict[str, Any]:
        import cv2

        torch, up = self.torch, self.up
        conv = up.conversation_lib.conv_templates["llava_v1"].copy()  # chat.py L155-168
        conv.messages = []
        prompt = up.utils.DEFAULT_IMAGE_TOKEN + "\n " + instruction_text  # ValDataset L396-398 format
        prompt = prompt.replace(up.utils.DEFAULT_IMAGE_TOKEN, up.utils.DEFAULT_IM_START_TOKEN
                                + up.utils.DEFAULT_IMAGE_TOKEN + up.utils.DEFAULT_IM_END_TOKEN)
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], "")
        prompt = conv.get_prompt()
        if prompt != build_prompt(instruction_text):
            raise RuntimeError(f"prompt mismatch with upstream:\n  upstream: {prompt!r}\n  ours: {build_prompt(instruction_text)!r}")
        image_np = cv2.imread(str(image_path))  # L175-177
        if image_np is None:
            raise FileNotFoundError(image_path)
        image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        original_size = image_np.shape[:2]
        image_clip = self.clip_image_processor.preprocess(image_np, return_tensors="pt")["pixel_values"][0]  # L179-191
        image_clip = image_clip.unsqueeze(0).cuda().to(self.dtype)
        image = self.transform.apply_image(image_np)  # L193-206
        resize = image.shape[:2]
        image = up.chat.preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous()).unsqueeze(0).cuda().to(self.dtype)
        input_ids = up.tokenizer_image_token(prompt, self.tok, return_tensors="pt").unsqueeze(0).cuda()  # L208-209
        return {"input_ids": input_ids, "images_clip": image_clip, "images": image, "resize": tuple(resize),
                "original_size": tuple(original_size), "image_embeddings": None}

    def chain(self, prep: Dict[str, Any], item: Item, sample_idx: int) -> ChainOutput:
        torch, model, args = self.torch, self.model, self.args
        seed = chain_seed(args.gen_seed, item["item_id"], sample_idx)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            outputs = model.generate(  # LISA.py L356-363 (+ sampling kwargs for chains 1..K)
                images=prep["images_clip"], input_ids=prep["input_ids"], max_new_tokens=args.max_new_tokens,
                num_beams=1, output_hidden_states=True, return_dict_in_generate=True,
                **self.sampling.hf_kwargs(sample_idx),
            )
            # LISA's forward returns only the final (normed) hidden states (llava_llama.py L124-133).
            steps = [h if torch.is_tensor(h) else h[-1] for h in outputs.hidden_states]
            output_ids = outputs.sequences  # L365
            n_in = prep["input_ids"].shape[1]
            gen_ids = output_ids[0, n_in:].tolist()
            n_gen = len(gen_ids)
            if steps[-1].shape[1] > 1 or n_gen == 1:
                output_hidden_states = steps[-1]  # L364: no KV cache -> last step spans the whole sequence
            else:  # a KV cache was used after all: rebuild the sequence from the per-step states
                output_hidden_states = torch.cat(steps, dim=1)
            step_logits = [model.lm_head(steps[t][:, -1, :]).float()[0] for t in range(n_gen)]  # llava_llama.py L104-105
            stats = step_stats_torch(step_logits, gen_ids, self.seg_idx, k=args.logprob_top_k, decode=self._decode_one)
            seg_token_mask = output_ids[:, 1:] == self.seg_idx  # L367-375
            seg_token_mask = torch.cat(
                [torch.zeros((seg_token_mask.shape[0], IMAGE_TOKEN_HACK)).bool().cuda(), seg_token_mask], dim=1)
            if seg_token_mask.shape[1] != output_hidden_states.shape[1]:
                raise RuntimeError(f"[SEG] mask length {seg_token_mask.shape[1]} != hidden length "
                                   f"{output_hidden_states.shape[1]}")
            hidden = torch.stack([model.model.text_hidden_fcs[0](output_hidden_states)], dim=-1).sum(dim=-1)  # L377-382
            pred_embeddings = hidden[seg_token_mask]  # L383, (n_seg, 256)
            n_seg = int(pred_embeddings.shape[0])
            mask = alt = mask_logits = None
            iou = None
            if n_seg:
                if prep["image_embeddings"] is None:  # same for every chain of an item
                    prep["image_embeddings"] = model.get_visual_embs(prep["images"])  # L397
                vm = model.model.visual_model
                use = pred_embeddings[:1] if args.multi_seg == "first" else pred_embeddings
                logit_maps, ious = [], []
                for emb in use:
                    sparse, dense = vm.prompt_encoder(points=None, boxes=None, masks=None,
                                                      text_embeds=emb.view(1, 1, -1))  # L402-410
                    sparse = sparse.to(emb.dtype)  # L412
                    low_res, iou_pred = vm.mask_decoder(  # L413-419
                        image_embeddings=prep["image_embeddings"][0].unsqueeze(0),
                        image_pe=vm.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
                        dense_prompt_embeddings=dense, multimask_output=False)
                    pm = vm.postprocess_masks(low_res, input_size=prep["resize"], original_size=prep["original_size"])  # L420-424
                    logit_maps.append(pm[0, 0])
                    ious.append(float(iou_pred.reshape(-1)[0].float()))
                stack = torch.stack(logit_maps, dim=0)
                merged = stack.max(dim=0).values  # union of the per-[SEG] masks for any threshold
                if args.mask_threshold == 0.5:
                    mask = (merged > 0).cpu().numpy()  # chat.py L231
                else:
                    mask = (torch.sigmoid(merged) > args.mask_threshold).cpu().numpy()
                if args.alt_threshold is not None:
                    alt = (torch.sigmoid(merged) > args.alt_threshold).cpu().numpy()
                mask_logits = merged.float().cpu().numpy()
                iou = ious[0]
        return ChainOutput(
            text=self._decode_text(gen_ids), seg_emitted=n_seg > 0, stats=stats, mask=mask, alt_mask=alt,
            mask_logits=mask_logits, seg_pred_iou=iou, extra={"x_seg_masks_decoded": 0 if mask is None else
                                                              (1 if args.multi_seg == "first" else n_seg)},
        )

    def _decode_one(self, tid: int) -> str:
        return self.tok.convert_ids_to_tokens(int(tid)).replace("▁", " ")

    def _decode_text(self, gen_ids: Sequence[int]) -> str:
        ids = list(gen_ids)
        if ids and ids[-1] == self.tok.eos_token_id:
            ids = ids[:-1]
        return self.tok.decode(ids, skip_special_tokens=False).strip()

    def recover(self) -> None:
        self.torch.cuda.empty_cache()


# --------------------------------------------------------------------------- dry-run backend


class DryLISA:
    """No model: synthetic chains in LISA's conventions (``"Sure, it is [SEG]."``, no mask without ``[SEG]``)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stub = DryRunModel(seed=args.gen_seed, top_k=args.logprob_top_k, text_format="seg_token",
                                out_hw=(256, 256), fail_prob=args.dry_run_fail_prob, no_answer_prob=0.2)
        self.vocab = StubVocab(seg_token=SEG_TOKEN, eos_token="</s>")

    def prepare(self, item: Item, image_path: Path, instruction_text: str) -> Dict[str, Any]:
        from PIL import Image

        with Image.open(image_path) as im:
            img = im.convert("RGB")
        h, w = check_image(img)
        sam_hw = resize_longest_side_shape(h, w, SAM_SIZE)
        if img.resize(sam_hw[::-1]).size != (SAM_SIZE, SAM_SIZE):
            raise RuntimeError("SAM resize shape")
        return {"prompt": build_prompt(instruction_text), "original_size": (h, w)}

    def chain(self, prep: Dict[str, Any], item: Item, sample_idx: int) -> ChainOutput:
        args = self.args
        self.stub.maybe_fail(item, sample_idx)
        gen = self.stub.generate(item, sample_idx)
        rng = self.stub.rng(item["item_id"], sample_idx, "lisa")
        if gen.emitted:
            text = "Sure, it is [SEG]." if rng.random() > 0.05 else "Sure, it is [SEG] and [SEG]."
        else:
            text = "I'm sorry, I can't find it in this image."
        ids, pieces = self.vocab.encode(text)
        stats = step_stats_numpy(stub_step_logits(rng, ids, self.vocab), ids, self.vocab.SEG,
                                 k=args.logprob_top_k, decode=self.vocab.decode_one)
        n_seg = len(stats.seg_steps())
        mask = alt = logits = None
        iou = None
        if n_seg:
            seg = self.stub.segment(item, sample_idx)  # SAM ViT-H low-res masks are 256x256
            best, iou = seg.best()
            logits = upsample_bilinear(stub_mask_logits(rng, best), prep["original_size"])
            mask = threshold_logits(logits, args.mask_threshold)
            alt = None if args.alt_threshold is None else threshold_logits(logits, args.alt_threshold)
        return ChainOutput(text="".join(pieces[:-1]), seg_emitted=n_seg > 0, stats=stats, mask=mask, alt_mask=alt,
                           mask_logits=logits, seg_pred_iou=iou,
                           extra={"x_seg_masks_decoded": 0 if mask is None else (1 if args.multi_seg == "first" else n_seg)})

    def recover(self) -> None:
        pass


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m inference.lisa.run", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    add_seg_args(ap, template_default="reasonseg", max_new_tokens_default=512,  # chat.py L217
                 alt_threshold_default=None, native_threshold=0.5)
    m = ap.add_argument_group("LISA")
    m.add_argument("--model-path", default=HF_REPO, help=f"HF id or local dir (default {HF_REPO})")
    m.add_argument("--lisa-repo", default=os.environ.get("LISA_REPO"),
                   help=f"checkout of {UPSTREAM_REPO} at {UPSTREAM_COMMIT[:7]} (env LISA_REPO)")
    m.add_argument("--vision-tower", default=VISION_TOWER_DEFAULT, help=f"CLIP tower (default {VISION_TOWER_DEFAULT})")
    m.add_argument("--precision", default="bf16", choices=["bf16", "fp32", "fp16"],
                   help="bf16 (default, as chat.py); fp16 only together with --load-in-8bit/4bit")
    m.add_argument("--load-in-8bit", action="store_true", help="chat.py's 8-bit option (untested here)")
    m.add_argument("--load-in-4bit", action="store_true", help="chat.py's 4-bit option (untested here)")
    m.add_argument("--multi-seg", default="first", choices=["first", "union"],
                   help="several [SEG] tokens: first mask (chat.py, default) or their union")
    m.add_argument("--local_rank", "--local-rank", dest="local_rank", type=int, default=0, help="CUDA device index")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    normalise_thresholds(args)
    quant = "bnb-int8" if args.load_in_8bit else "bnb-nf4" if args.load_in_4bit else None
    if args.load_in_8bit and args.load_in_4bit:
        raise SystemExit("--load-in-8bit and --load-in-4bit are exclusive")
    if quant and args.precision != "fp16":
        raise SystemExit("chat.py's quantized paths run with --precision fp16 (README); pass --precision fp16")
    if args.dry_run:
        backend: Any = DryLISA(args)
    else:
        if not args.lisa_repo:
            raise SystemExit("real runs need --lisa-repo (see inference/lisa/README.md)")
        backend = LISABackend(args)
    model = MODEL + ("-8bit" if args.load_in_8bit else "-4bit" if args.load_in_4bit else "")
    notes = (
        f"LISA-7B-v1 via an instrumented copy of LISAForCausalLM.evaluate + chat.py preprocessing "
        f"({UPSTREAM_REPO}@{UPSTREAM_COMMIT}). No [SEG] -> no mask (upstream behaviour); "
        f"multiple [SEG] -> {args.multi_seg}. Mask at sigmoid > {args.mask_threshold:g} (upstream: logits > 0). "
        "Token signals from raw lm_head logits of every step."
    )
    if quant:
        notes += f" QUANTIZED ({quant}) via chat.py's options; untested here."
    if args.dry_run:
        notes += " DRY RUN: synthetic outputs, no model loaded."
    spec = AdapterSpec(
        model=model,
        weights={"model": f"{HF_REPO}@{HF_REVISION}" if args.model_path == HF_REPO else args.model_path,
                 "vision_tower": args.vision_tower, "precision": args.precision, "quantization": quant},
        upstream={"repo": UPSTREAM_REPO, "commit": UPSTREAM_COMMIT, "entry": "chat.py",
                  "evaluate": "model/LISA.py L345-427", "prompt": "utils/dataset.py ValDataset L394-399"},
        notes=notes,
        decoding_extra={"seg_token": SEG_TOKEN, "multi_seg": args.multi_seg, "quantization": quant},
        extra_meta={"x_seg_token": SEG_TOKEN},
        code_files=[__file__],
    )
    return run_adapter(args, spec, backend)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
