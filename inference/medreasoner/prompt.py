"""MedReasoner prompt construction, mirrored from upstream.

Upstream (PRIS-CV/MedReasoner @ 920fc2cf09f3620fcd33bdc62ba5db7d538b5662):

* ``eval/eval.py`` L40-L104 ``prepare_message(item, think="True")``: the
  user-prompt template (L42-L77) is formatted with ``Question`` =
  ``item['prompt'][0]['content']`` and the fixed ``Answer`` example
  (L97-L102), and sent as ``[{"type": "image"}, {"type": "text"}]`` content,
  so the literal ``"<image>\\n"`` at the start of the template stays in the
  text *after* the image placeholder. ``eval/vllm_eval.py`` L35-L112 builds the
  same text. This is the evaluation the paper's numbers come from, and it is
  this module's default (``variant="eval"``).
* ``verl/utils/dataset/rl_dataset.py`` L462-L527 ``UMRGDataset._build_messages``
  (RL training) uses the *same* template string but splits it on ``<image>``
  (L515-L525), so the image placeholder *replaces* the literal ``<image>``.
  Training and evaluation prompts therefore differ by the 7-character text
  ``"<image>"``. ``variant="train"`` reproduces the training form.

The template is the same string in all three files (SHA-256 below, checked
by ``tests/test_adapters_modern.py`` against a local copy of upstream when
available). ``items.jsonl``'s ``prompt_medreasoner`` is the parquet's
``prompt[0].content`` verbatim; :func:`question_text` returns it unstripped,
as upstream does (plan §16 Amendment 1), and that is inserted as ``{Question}``.

Chat rendering: the released checkpoints' ``chat_template.jinja``
(zzzyzh/MedReasoner-Soft-7B @ 14c68998, identical for Hard @ 1e53d235) adds
the default system prompt when the first message is not a system message,
which ``eval/eval.py`` relies on (it sends no system message; ``vllm_eval.py``
sends the same text explicitly). :func:`render_chat` reproduces that template
for the message shapes used here; real runs render with the HF processor
(``processor.apply_chat_template``, as ``eval/eval.py`` L107) and log a warning
if the two ever differ.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Tuple

#: ``eval/eval.py`` L42-L77 (== rl_dataset.py L465-L499 == vllm_eval.py L37-L71), byte for byte.
USER_PROMPT_TEMPLATE: str = (
    "<image>\n"
    "This is a medical image localization task. Modalities include X-ray, CT, MRI, ultrasound, endoscopy, fundus, pathology, dermoscopy, and mammography.\n"
    "The question provides only implicit cues about the target region. Begin by inferring its likely focus as a clinician would.\n"
    "Your goal is to use rigorous visual reasoning to identify the anatomical or pathological region implied by the question and precisely locate it in the image.\n\n"

    "Think step by step to answer the question and accurately ground the target in the image.\n"
    "Question: {Question}\n\n"

    "Step-by-step guidelines:\n"
    "1. Interpreting the vague question: The question may not explicitly describe the target. Start by hypothesizing its implied intent using prior clinical knowledge and general context.\n"
    "2. Gathering visual evidence: Systematically inspect the image and extract relevant visual features—such as shape, edge definition, brightness or density, symmetry, texture, and structural heterogeneity—to validate or revise your initial hypothesis.\n"
    "3. Inferring the most likely target region: Integrate your clinical hypothesis with visual observations. Narrow down to a single region that best matches the implied intent of the question, guided by the most salient visual cues.\n"
    "4. Delivering precise localization: Express your conclusion by providing only spatial location details (bounding box and points). Omit diagnosis or classification.\n"
    "5. Resolving inconsistencies: If earlier reasoning conflicts with visible evidence, revise your interpretation and prioritize the observed visual data.\n\n"

    "Output Formats:\n"
    "Your response must adhere to a strict format, containing exactly one <think> block followed immediately by one <answer> block:\n"
    "- <think>...</think>: Use clinical reasoning to precisely explain how the observed visual features and relevant medical context were integrated to determine the target region in the image.\n"
    "- <answer>...</answer>: This section must contain a JSON object with the following keys and values:\n"
    "    \"bbox\": the tightest bounding box enclosing the target region.\n"
    "    \"points_1\": a primary key point within the bbox, on the target region.\n"
    "    \"points_2\": a second, distinct key point within the target region.\n\n"

    "Response Rules:\n"
    "- The entire output must be a single continuous string, containing precisely one <think> block and one <answer> block, with no additional text or formatting.\n"
    "- The <think> section must exclusively reflect confident clinical reasoning focused on precise localization, without any hedging, ambiguity, or expressions of uncertainty.\n"
    "- The <answer> block must not be empty. You must always output a valid bounding box and two key points.\n"
    "- The bounding box must be the tightest possible rectangle that completely encloses the target region, excluding any background pixels.\n"
    "- The two key points must have distinct coordinates, lie strictly within the target region, and correspond to different salient visual cues.\n\n"

    "Example Output:\n"
    "<think> thinking process here </think>"
    "<answer>{Answer}</answer>"
)

#: SHA-256 of :data:`USER_PROMPT_TEMPLATE` (UTF-8), as computed from upstream eval/eval.py @ 920fc2c.
USER_PROMPT_TEMPLATE_SHA256 = "829e9e810c4f82e20f9c250e105d898c6781be8c6f35b9192ae18124207dcb39"

#: ``eval/eval.py`` L100 (the ``Answer=`` argument of ``str.format``).
ANSWER_EXAMPLE = "{'bbox': [xmin, ymin, xmax, ymax], 'points_1': [x1, y1], 'points_2': [x2, y2]}"

#: Default system prompt inserted by the checkpoints' ``chat_template.jinja``.
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

PROMPT_VARIANTS: Tuple[str, ...] = ("eval", "train")

IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"


def question_text(item: Dict[str, Any]) -> str:
    """``{Question}`` for an item: ``prompt_medreasoner`` verbatim (not stripped).

    Plan §16 Amendment 1 (2026-11-17): MedReasoner gets the question
    verbatim, as upstream ``eval/eval.py`` (``prompt[0].content``) and its RL
    training prompts do; §4's leading/trailing whitespace stripping applies
    to the other models only (``inference.lisa.segtoken.instruction``). The
    two forms differ on 7 of the 2,480 test items, each by one trailing space
    (``docs/amendments_pending/inference.md`` A). A whitespace-only question
    is still an error.
    """
    question = str(item.get("prompt_medreasoner") or "")
    if not question.strip():
        raise ValueError(f"item {item.get('item_id')!r} has no prompt_medreasoner")
    return question


def user_prompt_text(question: str) -> str:
    """The upstream user text for ``question`` (``eval/eval.py`` L97-L102)."""
    if not isinstance(question, str) or not question:
        raise ValueError("question must be a non-empty string (items.jsonl prompt_medreasoner)")
    return USER_PROMPT_TEMPLATE.format(Question=question, Answer=ANSWER_EXAMPLE)


def build_messages(question: str, image: Any = None, variant: str = "eval") -> List[Dict[str, Any]]:
    """Chat messages as upstream builds them.

    ``variant="eval"``: ``eval/eval.py`` L94-L104 (image part, then the whole
    template text including its literal ``"<image>\\n"``).
    ``variant="train"``: ``rl_dataset.py`` L501-L527 (the template split on
    ``<image>``; the image part replaces the literal).

    ``image`` is attached to the image part (``{"type": "image", "image": image}``)
    like ``eval.py``; it does not affect the rendered text.
    """
    text = user_prompt_text(question)
    if variant == "eval":
        content: List[Dict[str, Any]] = [{"type": "image", "image": image}, {"type": "text", "text": text}]
    elif variant == "train":
        content = []
        for segment in (s for s in re.split("(<image>|<video>)", text) if s != ""):
            if segment == "<image>":
                content.append({"type": "image", "image": image})
            elif segment == "<video>":
                content.append({"type": "video"})
            else:
                content.append({"type": "text", "text": segment})
    else:
        raise ValueError(f"variant must be one of {PROMPT_VARIANTS}, got {variant!r}")
    return [{"role": "user", "content": content}]


def render_chat(messages: List[Dict[str, Any]], add_generation_prompt: bool = True) -> str:
    """Render ``messages`` with the checkpoints' ``chat_template.jinja`` (no ``add_vision_id``).

    Covers string content and lists of image/video/text parts, which is all
    this adapter produces. Real runs use ``processor.apply_chat_template``
    instead and compare against this (see :class:`engine.VllmReasoner`).
    """
    out: List[str] = []
    for i, msg in enumerate(messages):
        if i == 0 and msg.get("role") != "system":
            out.append(f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n")
        out.append(f"<|im_start|>{msg['role']}\n")
        content = msg["content"]
        if isinstance(content, str):
            out.append(f"{content}<|im_end|>\n")
            continue
        for part in content:
            if part.get("type") == "image" or "image" in part or "image_url" in part:
                out.append(IMAGE_PLACEHOLDER)
            elif part.get("type") == "video" or "video" in part:
                out.append(VIDEO_PLACEHOLDER)
            elif "text" in part:
                out.append(str(part["text"]))
        out.append("<|im_end|>\n")
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
    return "".join(out)


def template_sha256() -> str:
    return hashlib.sha256(USER_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- vision frame


def qwen_smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 56 * 56,
    max_pixels: int = 14 * 14 * 4 * 1280,
) -> Tuple[int, int]:
    """Qwen2-VL ``smart_resize`` (transformers v4.52.4
    ``models/qwen2_vl/image_processing_qwen2_vl.py`` L55-L83).

    Qwen2.5-VL emits absolute coordinates in the *resized* frame, so the
    adapter checks that the 840x840 U-MRG images are not resized (840 = 30 x
    28): then the model's coordinates are already in the 840 frame, which is
    what upstream ``eval.py``/``statistic.py`` assume (they never rescale).
    """
    if height < factor or width < factor:
        raise ValueError(f"height:{height} and width:{width} must be larger than factor:{factor}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def check_frame_preserved(
    height: int,
    width: int,
    *,
    min_pixels: Optional[int],
    max_pixels: Optional[int],
    patch_size: int = 14,
    merge_size: int = 2,
) -> Tuple[int, int]:
    """Raise if the vision processor would resize ``height x width`` (coordinates would change frame).

    Defaults are the released ``preprocessor_config.json`` values
    (min_pixels 3136, max_pixels 12845056, patch 14, merge 2).
    """
    factor = patch_size * merge_size
    hw = qwen_smart_resize(
        height, width, factor=factor,
        min_pixels=3136 if min_pixels is None else int(min_pixels),
        max_pixels=12845056 if max_pixels is None else int(max_pixels),
    )
    if hw != (height, width):
        raise ValueError(
            f"the Qwen2.5-VL processor would resize {height}x{width} to {hw[0]}x{hw[1]}; model coordinates "
            "would then not be in the 840 frame that upstream eval assumes"
        )
    return hw
