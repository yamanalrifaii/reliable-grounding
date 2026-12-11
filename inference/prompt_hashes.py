"""sha256 of each adapter's ``build_prompt()`` output over the 2,480 test items (plan §4, §8.1 item 1).

For every (model, template) pair the plan uses, the prompt of every item is
built in ``items.jsonl`` row order (``row_idx`` 0..2479) by the adapter's own
dry-run prompt builder, checked against the §4 template string, and the
prompts are hashed together: **sha256 of the UTF-8 bytes of all prompts
concatenated in row order, with no separator**. The lines this prints go to
the "TO APPEND before the first GPU run" section of
``docs/power/outputs/prereg_sha256.txt``.

What "``build_prompt()`` output" is per adapter (the text the adapter hands
to the model's own tokenizer/template code):

* MedReasoner-Soft / -Hard (§4.1): ``engine.StubReasoner.build_prompt`` = the
  checkpoint chat template rendered by ``prompt.render_chat`` (system turn,
  image placeholder ``<|vision_start|><|image_pad|><|vision_end|>``, the
  ``think=True`` user text with ``prompt.question_text(item)``, generation
  prompt). Real runs render with ``processor.apply_chat_template`` and log a
  warning if it differs from this text.
* MedPLIB (§4.2, §4.7): ``medplib.run.build_prompt(instruction)``, the v1
  conversation cut after ``ASSISTANT:``.
* LISA (§4.3, §4.7): ``lisa.run.build_prompt(instruction)``, the ``llava_v1``
  conversation.
* Citrus-V (§4.4; conditional, §3.2): ``citrus_v.run.user_content(instruction)``,
  the user message ms-swift's ``citrus_v_infer`` template then wraps.

Usage::

    python -I -m inference.prompt_hashes                       # print the manifest lines
    python -I -m inference.prompt_hashes --check-manifest docs/power/outputs/prereg_sha256.txt
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from inference.common.items import Item, read_items
from inference.common.paths import PROJECT_ROOT

#: sha256 of the literal template strings, as in the manifest's "prompt templates" block (plan §4).
TEMPLATE_SHA256: Dict[str, str] = {
    "think=True": "829e9e810c4f82e20f9c250e105d898c6781be8c6f35b9192ae18124207dcb39",
    "mecovqa": "cb27fed927ca3f16a4f713a138d4dbdac54629c4da63a2e4b304c1ed700ab000",
    "reasonseg": "188f3e1b03e96320ee556ac489b9d44d1fe0447b2971865962b0107dc6c490d6",
    "explicit-category": "d7a6466a4743deaf5d6752874d9ceac32453346c04577a0bf3be41c86e7ba0dd",
}
N_TEST_ITEMS = 2480


@dataclass(frozen=True)
class PromptPair:
    """One (model, template) pair of the plan and where it is used."""

    model: str
    template: str
    where: str


#: Every (model, template) pair plan §4 and §4.7 use, in manifest order.
PAIRS: Sequence[PromptPair] = (
    PromptPair("medreasoner-soft-7b", "think=True", "plan §4.1"),
    PromptPair("medreasoner-hard-7b", "think=True", "plan §4.1"),
    PromptPair("medplib-7b-2e", "mecovqa", "plan §4.2"),
    PromptPair("medplib-7b-2e", "reasonseg", "plan §4.7, secondary"),
    PromptPair("medplib-7b-2e", "explicit-category", "plan §4.7, secondary"),
    PromptPair("lisa-7b-v1", "reasonseg", "plan §4.3"),
    PromptPair("lisa-7b-v1", "mecovqa", "plan §4.7, secondary"),
    PromptPair("citrus-v-8b", "mecovqa", "plan §4.4, only if included (§3.2)"),
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def template_string(model: str, template: str) -> str:
    """The literal template string behind a pair (placeholders unfilled)."""
    if model.startswith("medreasoner-"):
        from inference.medreasoner import prompt as P

        return P.USER_PROMPT_TEMPLATE
    from inference.lisa.segtoken import PROMPT_TEMPLATES

    return PROMPT_TEMPLATES[template]


def prompt_builder(model: str, template: str) -> Callable[[Item], str]:
    """``item -> prompt`` exactly as the adapter builds it in ``--dry-run`` (see module docstring)."""
    if model.startswith("medreasoner-"):
        from inference.medreasoner import prompt as P
        from inference.medreasoner.engine import SamplingConfig, StubReasoner

        if template != "think=True":
            raise ValueError(f"MedReasoner has only the think=True template, not {template!r}")
        reasoner = StubReasoner(None, SamplingConfig(), "eval")
        return lambda item: reasoner.build_prompt(P.question_text(item), None)
    from inference.lisa import segtoken

    fmt = segtoken.resolve_prompt_format(template)
    if model.startswith("medplib-"):
        from inference.medplib.run import build_prompt as wrap
    elif model.startswith("lisa-"):
        from inference.lisa.run import build_prompt as wrap
    elif model.startswith("citrus-v-"):
        from inference.citrus_v.run import user_content as wrap
    else:
        raise ValueError(f"no prompt builder for model {model!r}")
    return lambda item: wrap(segtoken.instruction(item, fmt))


def filled_template(model: str, template: str, item: Item) -> str:
    """The §4 template with its placeholders filled for ``item`` (the text every prompt must contain)."""
    if model.startswith("medreasoner-"):
        from inference.medreasoner import prompt as P

        return P.user_prompt_text(P.question_text(item))
    from inference.lisa import segtoken

    return segtoken.instruction(item, segtoken.PROMPT_TEMPLATES[template])


def check_pair(model: str, template: str, items: Sequence[Item], prompts: Sequence[str]) -> List[str]:
    """Problems with one pair's prompts: template hash, and every prompt containing its filled template once."""
    probs: List[str] = []
    got = _sha256(template_string(model, template))
    if got != TEMPLATE_SHA256[template]:
        probs.append(f"{model} {template}: template sha256 {got} != plan/manifest {TEMPLATE_SHA256[template]}")
    for item, prompt in zip(items, prompts):
        if prompt.count(filled_template(model, template, item)) != 1:
            probs.append(f"{model} {template}: prompt of {item['item_id']!r} does not contain its filled template once")
            if len(probs) > 20:
                break
    return probs


def pair_hash(prompts: Iterable[str]) -> str:
    """sha256 of the UTF-8 prompts concatenated in the given order, no separator."""
    h = hashlib.sha256()
    for p in prompts:
        h.update(p.encode("utf-8"))
    return h.hexdigest()


def manifest_line(pair: PromptPair, digest: str, n_items: int) -> str:
    """One manifest line; it contains ' template ' so the manifest's ``shasum -c`` filter skips it."""
    return (f"{digest} build_prompt() template {pair.template} model {pair.model} ({pair.where}): "
            f"{n_items} items in row order, UTF-8 prompts concatenated without separator")


def compute(items: Sequence[Item], pairs: Sequence[PromptPair] = PAIRS) -> List[Dict[str, Any]]:
    """For each pair: ``{"pair", "sha256", "n_items", "problems", "line"}`` (items must be in row order)."""
    rows = [it.get("row_idx") for it in items]
    if rows != sorted(rows):
        raise ValueError("items must be in items.jsonl row order")
    out = []
    for pair in pairs:
        build = prompt_builder(pair.model, pair.template)
        prompts = [build(it) for it in items]
        digest = pair_hash(prompts)
        out.append({"pair": pair, "sha256": digest, "n_items": len(prompts),
                    "problems": check_pair(pair.model, pair.template, items, prompts),
                    "line": manifest_line(pair, digest, len(prompts))})
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m inference.prompt_hashes", description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", default=str(PROJECT_ROOT / "benchmark" / "items.jsonl"), help="benchmark items.jsonl")
    ap.add_argument("--check-manifest", default=None,
                    help="exit 1 unless every computed hash line is present in this manifest file")
    args = ap.parse_args(argv)
    items = sorted(read_items(args.items), key=lambda it: it["row_idx"])
    results = compute(items)
    problems = [p for r in results for p in r["problems"]]
    if len(items) != N_TEST_ITEMS:
        problems.append(f"{len(items)} items, expected {N_TEST_ITEMS}")
    for r in results:
        print(r["line"])
    if args.check_manifest:
        lines = set(Path(args.check_manifest).read_text(encoding="utf-8").splitlines())
        problems += [f"not in manifest: {r['line']}" for r in results if r["line"] not in lines]
    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
