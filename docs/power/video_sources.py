"""Video-level regrouping of 2-D colonoscopy sources (pre-registered rule V, analysis_plan.md S2.3).

The audit (``umrg_test_item_flags.csv``) treats every 2-D image as its own
volume group. That is wrong for sources whose images are consecutive frames of
colonoscopy videos: a test frame can sit a few frames away from a U-MRG-train
frame of the same video, which is video-level leakage that the image-level
groups cannot see. This script applies the plan's rule V and writes the item
overrides that ``cell_counts.py`` (and the benchmark package) apply on top of
the audit flags.

Rule V:

* **CVC-ClinicDB** (IDs ``<frame>.(1, 288, 384, 1)_...``): the release encodes
  only the frame number, not the video, so all test frames form one group
  ``CVC-ClinicDB|all``. Exposure flags are recomputed at that group level:
  ``umrg_train_same_volume = 1`` if U-MRG train holds any CVC-ClinicDB frame,
  ``mecovqa_same_volume = 1`` if any test frame already has a MeCoVQA match.
* **PolypGen**: where the ID carries a video key, items are grouped by it:
  ``<n>OLCV1_<video>`` -> ``PolypGen|OLCV1_<video>`` and
  ``<s>_endocv2021_positive_<frame>`` -> ``PolypGen|positive_seq<s>``.
  ``umrg_train_same_volume`` is recomputed against U-MRG-train PolypGen IDs
  parsed the same way. Other PolypGen names carry no video key and keep their
  image-level group.
* **Kvasir-SEG, NeoPolyp**: opaque per-image IDs, no recoverable video or
  patient key; image-level groups are kept (sensitivity analysis S-video in the
  plan drops them, with the rest of PolypGen, from every clean subset).

Clean flags are not stored here; ``cell_counts.py`` recomputes them from the
exposure flags with the audit's definitions.

Usage::

    .venv/bin/python -I docs/power/video_sources.py \
        --flags "<notes>/umrg_test_item_flags.csv" \
        --train-rows <audit meta>/train_rows.jsonl --out docs/power/outputs
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

CVC_RE = re.compile(r"^(\d+)\.\(1, 288, 384, 1\)_")
PG_OLCV_RE = re.compile(r"^\d+OLCV1_(\w+?)_endoscope")
PG_SEQ_RE = re.compile(r"^(\d+)_endocv2021_positive_\d+_endoscope")
CVC_GROUP = "CVC-ClinicDB|all"


def polypgen_key(item_id: str) -> str | None:
    """Video key of a PolypGen ID, or None when the name carries none."""
    m = PG_OLCV_RE.match(item_id)
    if m:
        return f"PolypGen|OLCV1_{m.group(1)}"
    m = PG_SEQ_RE.match(item_id)
    if m:
        return f"PolypGen|positive_seq{m.group(1)}"
    return None


def read_train_ids(path: Path) -> list[str]:
    """U-MRG train item IDs (``id`` field of the audit's train_rows.jsonl)."""
    with path.open() as fh:
        return [json.loads(line)["id"] for line in fh if line.strip()]


def build_overrides(flags: pd.DataFrame, train_ids: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Per-item overrides for the affected items, plus a human-readable report."""
    report: list[str] = []
    rows: list[dict[str, object]] = []

    # --- CVC-ClinicDB: one group for the whole dataset.
    cvc = flags[flags["source_dataset"] == "CVC-ClinicDB"]
    train_frames = sorted({int(m.group(1)) for i in train_ids if (m := CVC_RE.match(i))})
    test_frames = {r.id: int(CVC_RE.match(r.id).group(1)) for r in cvc.itertuples()}  # type: ignore[union-attr]
    dist = {i: min(abs(f - t) for t in train_frames) for i, f in test_frames.items()} if train_frames else {}
    cvc_train_exposed = int(bool(train_frames))
    cvc_mecovqa = int(cvc["mecovqa_same_volume"].max()) if len(cvc) else 0
    for r in cvc.itertuples():
        rows.append({"id": r.id, "source_dataset": r.source_dataset,
                     "volume_group_old": r.volume_group, "volume_group": CVC_GROUP,
                     "umrg_train_same_volume_old": int(r.umrg_train_same_volume),
                     "umrg_train_same_volume": cvc_train_exposed,
                     "mecovqa_same_volume_old": int(r.mecovqa_same_volume),
                     "mecovqa_same_volume": cvc_mecovqa,
                     "rule": f"V-CVC (nearest U-MRG-train frame {dist.get(r.id, 'n/a')} frames away)"})
    report += [
        "## CVC-ClinicDB",
        f"- test items: {len(cvc)} (image-level groups in the audit: {cvc['volume_group'].nunique()})",
        f"- distinct U-MRG-train frames: {len(train_frames)}",
        "- distance from each test frame to the nearest U-MRG-train frame: "
        + ", ".join(f"{f}->{dist[i]}" for i, f in sorted(test_frames.items(), key=lambda kv: kv[1])),
        f"- max distance: {max(dist.values()) if dist else 'n/a'} frames",
        f"- regrouped as `{CVC_GROUP}`; umrg_train_same_volume -> {cvc_train_exposed}; "
        f"mecovqa_same_volume -> {cvc_mecovqa} (test frames with a MeCoVQA exact-image match: "
        f"{int(cvc['mecovqa_exact_image'].sum())})",
        "",
    ]

    # --- PolypGen: regroup by video key where the ID has one.
    pg = flags[flags["source_dataset"] == "PolypGen"]
    train_keys = {k for i in train_ids if (k := polypgen_key(i)) is not None}
    n_keyed = 0
    leaked: list[str] = []
    for r in pg.itertuples():
        key = polypgen_key(r.id)
        if key is None:
            continue
        n_keyed += 1
        exposed = int(key in train_keys or bool(r.umrg_train_same_volume))
        if exposed and not r.umrg_train_same_volume:
            leaked.append(f"{r.id} ({key})")
        rows.append({"id": r.id, "source_dataset": r.source_dataset,
                     "volume_group_old": r.volume_group, "volume_group": key,
                     "umrg_train_same_volume_old": int(r.umrg_train_same_volume),
                     "umrg_train_same_volume": exposed,
                     "mecovqa_same_volume_old": int(r.mecovqa_same_volume),
                     "mecovqa_same_volume": int(r.mecovqa_same_volume),
                     "rule": "V-PolypGen (video key in ID)"})
    report += [
        "## PolypGen",
        f"- test items: {len(pg)}; with a video key in the ID: {n_keyed}",
        f"- U-MRG-train video keys: {len(train_keys)}",
        f"- newly U-MRG-train-exposed: {len(leaked)}" + (": " + "; ".join(leaked) if leaked else ""),
        "",
    ]

    # --- Kvasir-SEG and NeoPolyp: no key; report only.
    for ds in ["Kvasir-SEG", "NeoPolyp"]:
        sub = flags[flags["source_dataset"] == ds]
        report += [f"## {ds}", f"- test items: {len(sub)}; no video or patient key in the IDs; "
                   "image-level groups kept (sensitivity analysis S-video drops them).", ""]
    out = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    return out, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--flags", type=Path, required=True, help="umrg_test_item_flags.csv")
    ap.add_argument("--train-rows", type=Path, required=True, help="audit meta/train_rows.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    flags = pd.read_csv(args.flags)
    over, report = build_overrides(flags, read_train_ids(args.train_rows))
    over.to_csv(args.out / "video_source_overrides.csv", index=False)
    changed = over[(over["volume_group"] != over["volume_group_old"])
                   | (over["umrg_train_same_volume"] != over["umrg_train_same_volume_old"])
                   | (over["mecovqa_same_volume"] != over["mecovqa_same_volume_old"])]
    text = ["# Rule V: video-level regrouping of 2-D colonoscopy sources", "",
            f"Override rows: {len(over)}; rows that change a group or a flag: {len(changed)}.", ""] + report
    (args.out / "video_sources.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
