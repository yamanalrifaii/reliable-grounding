"""Build the U-MRG-14K corrections release (``release/umrg14k-corrections/``).

Regenerates ``corrected_targets.csv``, ``leakage_and_subsets.csv``, ``build_log.txt`` and
``SHA256SUMS`` from:

- ``benchmark/items.jsonl`` (through :func:`benchmark.items.load_items`), the audit table;
- the rule-V overlay ``docs/power/outputs/video_source_overrides.csv`` (through
  :func:`benchmark.items.load_analysis_items`, the analysis table every analysis of the paper uses);
- the two U-MRG-14K test parquet shards: released targets from ``reward_model.ground_truth`` and
  GT masks through :mod:`benchmark.gt` (``$UMRG_PARQUET_DIR`` or ``--parquet-dir``).

Nothing is copied on trust. The released targets are re-read from the parquet, the ID rule is
re-applied (``benchmark/build_items.py``), every corrected target is re-checked against its GT mask,
and every count is compared with ``benchmark/build_log.txt``, the paper's facts file (``paper_facts.json``) and
``docs/power/outputs/cell_counts.csv``. Input hashes are checked against the pre-registration
manifest. The standalone train-split script ``correct_train_targets.py`` is checked against the
same rule on all 2,480 test items and, when the audit's train metadata dump is present
(``data/umrg14k/meta/train_rows.jsonl``: IDs and released targets; nothing of it is written out),
on all 12,309 train IDs.

The outputs hold no question text, images or masks. Outputs are written only when every check
passes (the log is always written). The build is deterministic: no timestamps.

Usage (from the project root)::

    .venv/bin/python -I release/umrg14k-corrections/build.py                  # full build
    .venv/bin/python -I release/umrg14k-corrections/build.py --parquet-dir DIR
    .venv/bin/python -I release/umrg14k-corrections/build.py --sums-only      # only rewrite SHA256SUMS

Exit status 1 if any check fails.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from benchmark import gt as gtmod
from benchmark.build_items import (
    BOX_IOU_MIN,
    CORNER_TOL_PX,
    Log,
    correct_box,
    correct_points,
    corner_error,
    points_on_mask,
    scale_factor,
    source_size,
)
from benchmark.items import (
    CONTAMINATION_FLAGS,
    GROUP6_ORDER,
    ITEMS_PATH,
    PROJECT_ROOT,
    RULE_V_OVERRIDES_PATH,
    UMRG6K_ITEMS_PATH,
    load_analysis_items,
    load_items,
    rule_v_overrides,
)
from benchmark.metrics import box_iou, tight_box

HERE = Path(__file__).resolve().parent
BUILD_LOG = PROJECT_ROOT / "benchmark" / "build_log.txt"
FACTS = HERE / "paper_facts.json"  # copy of the paper's facts file (same SHA-256 as in build_log.txt)
CELL_COUNTS = PROJECT_ROOT / "docs" / "power" / "outputs" / "cell_counts.csv"
MANIFEST = PROJECT_ROOT / "docs" / "power" / "outputs" / "prereg_sha256.txt"
TRAIN_ROWS = PROJECT_ROOT / "data" / "umrg14k" / "meta" / "train_rows.jsonl"
TRAIN_SCRIPT = HERE / "correct_train_targets.py"
NOTES = "research_notes/Reliable grounding paper checks/umrg_bug_and_contamination.md"

OUT_TARGETS = "corrected_targets.csv"
OUT_LEAKAGE = "leakage_and_subsets.csv"
OUT_LOG = "build_log.txt"
OUT_SUMS = "SHA256SUMS"
SUMMED_FILES = ("LICENSE", "README.md", "build.py", OUT_LOG, "correct_train_targets.py", OUT_TARGETS, OUT_LEAKAGE,
                "paper_facts.json", "test_release.py")

RULE_CODE = {
    "IMIS shape tuple (K,H,W,1)": "imis_shape_tuple",
    "EndoVis seq_*": "endovis_seq",
    "PH2 IMD*": "ph2_imd",
    "SICAPv2 tile": "sicapv2_tile",
    "none": "none",
}
OOB_LIMIT = 840  # audit definition of "out of bounds": any coordinate > 840

TARGET_COLUMNS = [
    "item_id", "row_idx", "parquet_file", "parquet_row", "modality", "group6", "source_family",
    "source_dataset", "volume_group", "mis_scaled", "rule", "source_w", "source_h", "sx", "sy",
    "released_x1", "released_y1", "released_x2", "released_y2",
    "released_p1_x", "released_p1_y", "released_p2_x", "released_p2_y",
    "corrected_x1", "corrected_y1", "corrected_x2", "corrected_y2",
    "corrected_p1_x", "corrected_p1_y", "corrected_p2_x", "corrected_p2_y",
    "released_out_of_bounds",
    "mask_x1", "mask_y1", "mask_x2", "mask_y2",
    "released_box_iou_mask", "corrected_box_iou_mask", "corrected_corner_err_px",
    "released_points_on_mask", "corrected_p1_on_mask", "corrected_p2_on_mask", "mask_check_pass",
]
AUDIT_FLAGS = ("umrg_train_same_volume", "mecovqa_same_volume")  # the flags rule V overrides
SUBSETS_RULE_V = ("MedReasoner_trainvol_removed", "clean_MedReasoner", "clean_MedPLIB", "clean_BiomedParse",
                  "clean_UniBiomed", "clean_shared_strict", "clean_MedReasoner_novideo", "clean_shared_strict_novideo")
SUBSETS_AUDIT = ("clean_MedReasoner", "clean_MedPLIB", "clean_shared_strict")  # the clean flags rule V changes
LEAKAGE_COLUMNS = [
    "item_id", "row_idx", "modality", "group6", "source_family", "source_dataset", "volume_group",
    "volume_group_audit", "rule_v_override", "mis_scaled", *CONTAMINATION_FLAGS,
    *(f"{f}_audit" for f in AUDIT_FLAGS), *SUBSETS_RULE_V, *(f"{s}_audit" for s in SUBSETS_AUDIT),
]
FORBIDDEN_COLUMNS = {"query", "prompt", "prompt_medreasoner", "problem", "answer", "question", "images", "masks"}


# --------------------------------------------------------------------------- helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_train_script() -> ModuleType:
    """``correct_train_targets.py`` as a module (``-I`` keeps this folder off ``sys.path``)."""
    spec = importlib.util.spec_from_file_location("umrg_correct_train_targets", TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # keep __pycache__ out of the release folder
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = dont_write
    return mod


def fact(facts: dict[str, Any], key: str) -> dict[str, Any]:
    """``paper_facts.json`` entry (flat keys such as ``"audit.mis_scaled.n"``)."""
    return facts[key]


def fact_groups(facts: dict[str, Any], key: str) -> int:
    """Group count from a fact's display string, e.g. ``"759 items / 239 groups (30.6%)"``."""
    m = re.search(r"([\d,]+) items / ([\d,]+) groups", fact(facts, key)["display"])
    if m is None:
        raise ValueError(f"no 'items / groups' in facts[{key}].display")
    return int(m.group(2).replace(",", ""))


def manifest_hashes() -> dict[str, str]:
    out = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([0-9a-f]{64})  (\S+)$", line)
        if m:
            out[m.group(2)] = m.group(1)
    return out


def b01(v: Any) -> int:
    return int(bool(v))


def fmt_factor(f: float | None) -> str:
    return "1.0" if f is None else repr(float(f))


def groups(df: pd.DataFrame, mask: np.ndarray | None = None) -> int:
    """Distinct ``volume_group`` values among the rows selected by the boolean ``mask``."""
    sub = df if mask is None else df[np.asarray(mask, dtype=bool)]
    return int(sub["volume_group"].nunique())


class Checker:
    """A :class:`benchmark.build_items.Log` plus a helper for "computed vs reference" checks."""

    def __init__(self) -> None:
        self.log = Log()

    def __call__(self, text: str = "") -> None:
        self.log(text)

    def check(self, ok: bool, text: str) -> None:
        self.log.check(ok, text)

    def ref(self, name: str, computed: Any, expected: Any, source: str) -> None:
        self.log.check(computed == expected, f"{name}: {computed} (reference {expected}; {source})")

    def info(self, text: str) -> None:
        self.log(f"[--] {text}")


# --------------------------------------------------------------------------- parquet
def read_parquet_targets(shards: Sequence[Path]) -> list[dict[str, Any]]:
    """Released targets and IDs from the test shards (``reward_model`` and ``extra_info`` columns only)."""
    rows: list[dict[str, Any]] = []
    for shard in shards:
        pf = pq.ParquetFile(shard)
        k = 0
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["reward_model", "extra_info"])
            for r, e in zip(t.column("reward_model").to_pylist(), t.column("extra_info").to_pylist()):
                gt = json.loads(r["ground_truth"])
                rows.append({"parquet_file": shard.name, "parquet_row": k, "item_id": e["id"],
                             "index": int(e["index"]), "modality": e["modal"], "split": e["split"],
                             "box": [int(v) for v in gt["bbox_2d"]],
                             "points": [[int(x), int(y)] for x, y in gt["point_2d"]],
                             "ground_truth": r["ground_truth"]})
                k += 1
    return rows


# --------------------------------------------------------------------------- build
def build(parquet_dir: Path | None, train_rows: Path | None, out_dir: Path) -> int:
    c = Checker()
    c("U-MRG-14K corrections release -- build log")
    c("Generated by release/umrg14k-corrections/build.py. Deterministic: rerunning on the same inputs")
    c("reproduces every output file byte for byte (no timestamps).")
    c("[OK]/[FAIL] lines are checks; [--] lines are computed values with no independent reference.")
    c()

    # ---------------------------------------------------------------- inputs
    if parquet_dir is not None:
        os.environ[gtmod.PARQUET_DIR_ENV] = str(parquet_dir)
    shards = gtmod.test_shards()
    build_log = BUILD_LOG.read_text(encoding="utf-8")
    facts = json.loads(FACTS.read_text(encoding="utf-8"))
    manifest = manifest_hashes()
    c("== Inputs")
    c("Dataset: HF zzzyzh/U_MRG_14k, revision c09466bec193fc4600d1cfacde3e15918ba7e2a4, test split.")
    for p in (ITEMS_PATH, RULE_V_OVERRIDES_PATH, BUILD_LOG, UMRG6K_ITEMS_PATH):
        rel = p.relative_to(PROJECT_ROOT).as_posix()
        digest = sha256_file(p)
        c.check(manifest.get(rel) == digest, f"{rel}  sha256={digest}  (== docs/power/outputs/prereg_sha256.txt)")
    for s in shards:
        digest = sha256_file(s)
        c.check(f"  {s.name}  sha256={digest}" in build_log,
                f"{s.name}  sha256={digest}  (== benchmark/build_log.txt '== Inputs')")
    for p in (FACTS, CELL_COUNTS, TRAIN_SCRIPT):
        c(f"  reference {p.relative_to(PROJECT_ROOT).as_posix()}  sha256={sha256_file(p)}")
    items = load_items()
    audit = pd.DataFrame(items)
    ana = load_analysis_items()  # rule V
    ov = rule_v_overrides()
    n = len(items)
    c.check(list(audit["item_id"]) == list(ana["item_id"]) and list(ana["row_idx"]) == list(range(n)),
            "items.jsonl (audit table) and load_analysis_items() (rule-V table) list the same items in row_idx order")
    c()

    # ---------------------------------------------------------------- parquet vs items.jsonl
    prow = read_parquet_targets(shards)
    c("== Released targets: parquet vs items.jsonl")
    c.check(len(prow) == n, f"parquet test rows: {len(prow)} (items.jsonl: {n})")
    c.check(all(p["item_id"] == it["item_id"] and p["index"] == it["row_idx"] == i
                and p["parquet_file"] == it["parquet_file"] and p["parquet_row"] == it["parquet_row"]
                for i, (p, it) in enumerate(zip(prow, items))),
            "extra_info.id, extra_info.index and shard position == items.jsonl item_id, row_idx, parquet_file/row")
    c.check(all(p["split"] == "test" and p["modality"] == it["modality"] for p, it in zip(prow, items)),
            "extra_info.split == 'test' and extra_info.modal == items.jsonl modality for every row")
    c.check(all(p["box"] == it["gt_box_released"] and p["points"] == it["gt_points_released"]
                for p, it in zip(prow, items)),
            "reward_model.ground_truth bbox_2d/point_2d == items.jsonl gt_box_released/gt_points_released (2480/2480)")
    c()

    # ---------------------------------------------------------------- rule
    tmod = load_train_script()
    rule_names, factors, whs, cboxes, cpts = [], [], [], [], []
    mism_items, mism_train_script = 0, 0
    for p, it in zip(prow, items):
        rule, wh = source_size(p["item_id"])
        f = scale_factor(wh)
        cb, cp = correct_box(p["box"], f), correct_points(p["points"], f)
        rule_names.append(rule)
        factors.append(f)
        whs.append(wh)
        cboxes.append(cb)
        cpts.append(cp)
        mism_items += not (cb == it["gt_box"] and cp == it["gt_points"] and (f is not None) == it["mis_scaled"]
                           and (list(f) if f else None) == it["scale_factor"] and (list(wh) if wh else None) == it["source_wh"])
        t = tmod.correct_target(p["item_id"], {"bbox_2d": p["box"], "point_2d": p["points"]})
        code = RULE_CODE[rule] + ("_1024" if rule.startswith("IMIS") and f is None else "")
        mism_train_script += not (t["rule"] == code and t["factor"] == f and t["corrected_box"] == cb
                                  and t["corrected_points"] == cp and t["source_wh"] == wh)
    mis = np.array([f is not None for f in factors])
    c("== Target correction (ID rule of benchmark/build_items.py applied to the parquet targets)")
    c.check(mism_items == 0, f"rule output == items.jsonl gt_box, gt_points, mis_scaled, scale_factor, source_wh: "
                             f"{n - mism_items}/{n} items")
    c.check(mism_train_script == 0, f"correct_train_targets.py rule == benchmark/build_items.py rule on every test "
                                    f"item (rule, factor, corrected box and points): {n - mism_train_script}/{n}")
    c.ref("test items", n, fact(facts, "data.n_test_items")["value"], "facts data.n_test_items")
    c.check("[OK] test rows: 2480 (expected 2480)" in build_log, "benchmark/build_log.txt '[OK] test rows: 2480'")
    c.ref("mis-scaled test items", int(mis.sum()), fact(facts, "audit.mis_scaled.n")["value"], "facts audit.mis_scaled.n")
    c.check(f"[OK] mis_scaled by the ID rule: {int(mis.sum())} (expected 647, {100 * mis.mean():.1f}%)" in build_log,
            f"benchmark/build_log.txt '[OK] mis_scaled by the ID rule: {int(mis.sum())} (expected 647, {100 * mis.mean():.1f}%)'")
    c.ref("mis-scaled share", round(float(mis.mean()), 6), round(fact(facts, "audit.mis_scaled.pct")["value"], 6),
          "facts audit.mis_scaled.pct")
    by_size = collections.Counter((rule_names[i], tuple(whs[i])) for i in range(n) if mis[i])
    logged = collections.Counter()
    for m in re.finditer(r"^  (IMIS shape tuple \(K,H,W,1\)|EndoVis seq_\*|PH2 IMD\*|SICAPv2 tile)\s+(\d+)x(\d+)\s+"
                         r"[\d.]+ x [\d.]+\s+(\d+)\s*$", build_log, re.M):
        logged[(m.group(1), (int(m.group(2)), int(m.group(3))))] = int(m.group(4))
    c.check(by_size == logged, f"mis-scaled items by rule and source size ({len(by_size)} rows) == benchmark/build_log.txt "
                               "'Mis-scaled items by rule and source size'")
    by_code = collections.Counter(RULE_CODE[r] for r, f in zip(rule_names, factors) if f is not None)
    n1024 = sum(1 for r, f in zip(rule_names, factors) if r.startswith("IMIS") and f is None)
    c(f"  mis-scaled by rule: {dict(sorted(by_code.items()))}; IMIS sizes: "
      f"{len({wh for (r, wh) in by_size if r.startswith('IMIS')})}")
    c.ref("IMIS-tuple items mis-scaled", by_code["imis_shape_tuple"], fact(facts, "audit.mis_scaled.by_source.IMIS")["value"],
          "facts audit.mis_scaled.by_source.IMIS")
    c.check(f"IMIS items with a 1024x1024 source (factor 1, left unchanged): {n1024}" in build_log,
            f"IMIS 1024x1024 items left unchanged: {n1024} (== benchmark/build_log.txt)")
    fam = audit["source_family"].to_numpy()
    for family, total, k in (("IMIS", 584, 516), ("EndoVis", 110, 110), ("PH2", 20, 20), ("other", 1, 1),
                             ("BiomedParse", 1531, 0), ("SA-Med2D", 234, 0)):
        got = (int((fam == family).sum()), int((mis & (fam == family)).sum()))
        c.check(got == (total, k) and re.search(rf"^  {re.escape(family)}\s+{total}\s+{k}\s*$", build_log, re.M) is not None,
                f"source family {family}: {got[1]}/{got[0]} mis-scaled (== benchmark/build_log.txt '== Mis-scaled by source family')")
    oob = np.array([max(p["box"]) > OOB_LIMIT or max(v for q in p["points"] for v in q) > OOB_LIMIT for p in prow])
    c.ref("released targets with a coordinate > 840", int(oob.sum()), fact(facts, "audit.mis_scaled.out_of_bounds")["value"],
          "facts audit.mis_scaled.out_of_bounds")
    c.ref("out-of-bounds items that are not mis-scaled", int((oob & ~mis).sum()), 0, f"{NOTES} §0")
    c.ref("mis-scaled items inside the frame", int((mis & ~oob).sum()), 74, f"{NOTES} §0 '74 (3.0%) are wrong but stay in bounds'")
    c()

    # ---------------------------------------------------------------- masks
    c("== Verification against the GT masks (masks[0] of the parquet, read through benchmark.gt)")
    mboxes, ious_c, ious_r, cerr, rerr, pon, pon_r = [], [], [], [], [], [], []
    mism_mask = 0
    for i, it in enumerate(items):
        mask = gtmod.load_gt_mask(it["item_id"])
        mb = tight_box(mask)
        assert mb is not None
        mboxes.append(mb)
        ious_c.append(box_iou(cboxes[i], mb))
        ious_r.append(box_iou(prow[i]["box"], mb))
        cerr.append(corner_error(cboxes[i], mb))
        rerr.append(corner_error(prow[i]["box"], mb))
        pon.append(points_on_mask(cpts[i], mask))
        pon_r.append(points_on_mask(prow[i]["points"], mask))
        mism_mask += not (mb == it["gt_box_from_mask"] and round(ious_c[-1], 4) == it["gt_box_iou_mask"]
                          and pon[-1] == it["gt_points_on_mask"] and int(mask.sum()) == it["mask_area"])
    ious_c, ious_r, cerr, rerr = map(np.array, (ious_c, ious_r, cerr, rerr))
    pon, pon_r = np.array(pon), np.array(pon_r)
    c.check(mism_mask == 0, f"recomputed mask tight box, corrected-box IoU, points on mask and mask area == items.jsonl: "
                            f"{n - mism_mask}/{n}")
    census = rerr > CORNER_TOL_PX
    c.check(bool((census == mis).all()), f"ID rule == mask census (released box corner > {CORNER_TOL_PX} px from the mask "
                                         f"tight box): {int((census != mis).sum())} disagreements")
    line = (f"[OK] mis-scaled items, corrected box IoU vs mask tight box >= {BOX_IOU_MIN}: "
            f"{int((ious_c[mis] >= BOX_IOU_MIN).sum())}/{int(mis.sum())} (min {ious_c[mis].min():.3f}, "
            f"median {np.median(ious_c[mis]):.3f})")
    c.check(line in build_log and bool((ious_c[mis] >= BOX_IOU_MIN).all()), f"{line[5:]} (== benchmark/build_log.txt)")
    c.ref("min corrected-box IoU, mis-scaled items", round(float(ious_c[mis].min()), 3),
          fact(facts, "audit.mis_scaled.corrected_box_iou_min")["value"], "facts audit.mis_scaled.corrected_box_iou_min")
    line = (f"  mis-scaled items, max corner error after correction: max {cerr[mis].max():.0f} px, "
            f"mean {cerr[mis].mean():.2f} px")
    c.check(line in build_log, f"{line.strip()} (== benchmark/build_log.txt)")
    line = (f"  unchanged items, released box IoU vs mask tight box: >= {BOX_IOU_MIN} for "
            f"{int((ious_r[~mis] >= BOX_IOU_MIN).sum())}/{int((~mis).sum())} (min {ious_r[~mis].min():.3f}, "
            f"median {np.median(ious_r[~mis]):.3f})")
    c.check(line in build_log, f"{line.strip()} (== benchmark/build_log.txt)")
    c(f"  mis-scaled items, released box IoU vs mask tight box: max {ious_r[mis].max():.3f}; "
      f"IoU = 0 for {int((ious_r[mis] == 0).sum())}/{int(mis.sum())}")
    passes = ((ious_c >= BOX_IOU_MIN) | (cerr <= CORNER_TOL_PX)) & pon.all(axis=1)
    c.check(bool(passes.all()), f"every item passes (box IoU >= {BOX_IOU_MIN} or every corner within {CORNER_TOL_PX} px, "
                                f"and both points on the mask): {int(passes.sum())}/{n}")
    line = (f"  points on mask, mis-scaled items: {int(pon[mis].sum())}/{2 * int(mis.sum())} corrected "
            f"(released: {int(pon_r[mis].sum())})")
    c.check(line in build_log, f"{line.strip()} (== benchmark/build_log.txt)")
    c.ref("corrected points on mask, mis-scaled items", f"{int(pon[mis].sum())}/{2 * int(mis.sum())}",
          fact(facts, "audit.mis_scaled.points_on_mask_corrected")["value"], "facts audit.mis_scaled.points_on_mask_corrected")
    line = f"  points on mask, unchanged items: {int(pon[~mis].sum())}/{2 * int((~mis).sum())}"
    c.check(line in build_log, f"{line.strip()} (== benchmark/build_log.txt)")
    c()

    # ---------------------------------------------------------------- leakage and subsets
    c("== Leakage flags (items / volume groups); rule V = analysis table, audit = items.jsonl grouping")
    c.ref("rule-V override rows", len(ov), 27, "docs/power/outputs/video_sources.md 'Override rows: 27'")
    c.ref("volume groups, full test, rule V", groups(ana), fact(facts, "data.n_groups_ruleV")["value"], "facts data.n_groups_ruleV")
    c.ref("volume groups, full test, audit", groups(audit), fact(facts, "data.n_groups_package")["value"],
          "facts data.n_groups_package")
    for flag in CONTAMINATION_FLAGS:
        for label, df, key in (("rule V", ana, "ruleV"), ("audit", audit, "package")):
            m = df[flag].astype(bool).to_numpy()
            fk = f"audit.flag.{flag}.{key}"
            c.ref(f"{flag}, {label}", (int(m.sum()), groups(df, m)),
                  (fact(facts, fk)["value"], fact_groups(facts, fk)), f"facts {fk}")
        m = audit[flag].astype(bool).to_numpy()
        c.check(re.search(rf"^  {flag}\s+{int(m.sum())}\s*$", build_log, re.M) is not None,
                f"{flag}, audit: {int(m.sum())} items (== benchmark/build_log.txt '== Exposure flag counts')")
    leak_v = ana["umrg_train_same_volume"].astype(bool).to_numpy()
    c.ref("U-MRG-train same-volume share, rule V", round(float(leak_v.mean()), 6),
          round(fact(facts, "audit.leak.umrg_train.pct_ruleV")["value"], 6), "facts audit.leak.umrg_train.pct_ruleV")
    cm_v = ana["clean_MedReasoner"].astype(bool).to_numpy()
    c.ref("mis-scaled items outside clean_MedReasoner (rule V)", int((mis & ~cm_v).sum()),
          fact(facts, "audit.leak.mis_scaled_and_leaked")["value"], "facts audit.leak.mis_scaled_and_leaked")
    c()

    c("== Subsets (items / volume groups)")
    keyed = {"full": np.ones(n, bool), "mis_scaled": mis}
    for s in ("MedReasoner_trainvol_removed", "clean_MedReasoner", "clean_MedPLIB", "clean_BiomedParse",
              "clean_shared_strict", "mis_scaled", "clean_MedReasoner_novideo", "clean_shared_strict_novideo", "full"):
        mv = keyed.get(s, ana[s].astype(bool).to_numpy() if s in ana else None)
        fv = fact(facts, f"subset.{s}.ruleV")["value"]
        c.ref(f"{s}, rule V", (int(mv.sum()), groups(ana, mv)), (fv["items"], fv["groups"]), f"facts subset.{s}.ruleV")
        if s in ("MedReasoner_trainvol_removed",):
            ma = ~audit["umrg_train_same_volume"].astype(bool).to_numpy()
        elif s.endswith("_novideo"):
            base = audit[s.replace("_novideo", "")].astype(bool).to_numpy()
            ma = base & ~audit["source_dataset"].isin(("Kvasir-SEG", "NeoPolyp", "PolypGen")).to_numpy()
        else:
            ma = keyed.get(s, audit[s].astype(bool).to_numpy() if s in audit else None)
        fa = fact(facts, f"subset.{s}.package")["value"]
        c.ref(f"{s}, audit", (int(ma.sum()), groups(audit, ma)), (fa["items"], fa["groups"]), f"facts subset.{s}.package")
    # audit grouping: the benchmark build log's per-model table (items, groups, per cell, mis-scaled)
    for s in ("clean_MedReasoner", "clean_MedPLIB", "clean_BiomedParse", "clean_UniBiomed", "clean_shared_strict"):
        ma = audit[s].astype(bool).to_numpy()
        cells = [f"{int((ma & (audit.group6 == g).to_numpy()).sum())}/{groups(audit, ma & (audit.group6 == g).to_numpy())}"
                 for g in GROUP6_ORDER]
        pat = rf"^  {s}\s+{int(ma.sum())}\s+{groups(audit, ma)}\s+" + r"\s+".join(map(re.escape, cells)) + rf"\s+{int((ma & mis).sum())}\s*$"
        c.check(re.search(pat, build_log, re.M) is not None,
                f"{s}, audit: {int(ma.sum())} / {groups(audit, ma)}, cells {' '.join(cells)}, mis-scaled "
                f"{int((ma & mis).sum())} (== benchmark/build_log.txt '== Clean subsets per model')")
    ss_a = audit["clean_shared_strict"].astype(bool).to_numpy()
    c.ref("mis-scaled items inside clean_shared_strict, audit", int((ss_a & mis).sum()),
          fact(facts, "subset.clean_shared_strict.mis_scaled_package")["value"], "facts subset.clean_shared_strict.mis_scaled_package")
    c.ref("items excluded from clean_MedReasoner, rule V", int((~cm_v).sum()),
          fact(facts, "subset.clean_MedReasoner.excluded")["value"], "facts subset.clean_MedReasoner.excluded")
    cm_a = audit["clean_MedReasoner"].astype(bool).to_numpy()
    c.ref("items rule V moves out of clean_MedReasoner", int((cm_a & ~cm_v).sum()),
          fact(facts, "subset.ruleV.items_moved_clean_MedReasoner")["value"], "facts subset.ruleV.items_moved_clean_MedReasoner")
    c.check(not bool((cm_v & ~cm_a).any()), "rule V moves no item into clean_MedReasoner")
    ub = ana["clean_UniBiomed"].astype(bool).to_numpy()
    c.check(bool((ub == audit["clean_UniBiomed"].astype(bool).to_numpy()).all())
            and bool((ana["clean_BiomedParse"].to_numpy() == audit["clean_BiomedParse"].to_numpy()).all()),
            "clean_BiomedParse and clean_UniBiomed membership is the same under both groupings")
    c.info(f"clean_UniBiomed, rule V: {int(ub.sum())} items / {groups(ana, ub)} groups (not tabulated in facts.json)")
    ss_v = ana["clean_shared_strict"].astype(bool).to_numpy()
    c.info(f"mis-scaled items inside clean_shared_strict, rule V: {int((ss_v & mis).sum())} (not tabulated in facts.json)")
    # rule V per cell == the pre-registered cell_counts.csv
    cc = pd.read_csv(CELL_COUNTS)
    bad = []
    for r in cc.itertuples(index=False):
        mv = np.ones(n, bool) if r.subset == "full" else ana[r.subset].astype(bool).to_numpy()
        if r.cell != "POOLED":
            mv = mv & (ana["group6"] == r.cell).to_numpy()
        if (int(mv.sum()), groups(ana, mv)) != (int(r.items), int(r.groups)):
            bad.append(f"{r.subset}/{r.cell}")
    c.check(not bad, f"rule-V items / groups per subset and group6 cell == docs/power/outputs/cell_counts.csv "
                     f"({len(cc)} rows; mismatches: {bad or 0})")
    c()

    # ---------------------------------------------------------------- train split (ID rule only)
    c("== Train split: the ID rule of correct_train_targets.py on the 12,309 train IDs")
    if train_rows is not None and train_rows.is_file():
        c(f"  input: {train_rows.relative_to(PROJECT_ROOT).as_posix() if train_rows.is_relative_to(PROJECT_ROOT) else train_rows.name}"
          f"  sha256={sha256_file(train_rows)} (audit dump of the dataset viewer: IDs and released targets; "
          "only counts are written)")
        tr = [json.loads(line) for line in train_rows.open(encoding="utf-8") if line.strip()]
        t_mis = t_oob = t_oob_unflagged = t_offgrid = disagree_bi = 0
        disagree_ids: list[str] = []
        by_mod: collections.Counter = collections.Counter()
        for r in tr:
            t = tmod.correct_target(r["id"], r["gt"])
            o = tmod.out_of_bounds(t["released_box"], t["released_points"])
            t_oob += o
            if t["mis_scaled"]:
                t_mis += 1
                by_mod[r["modal"]] += 1
                vals = t["corrected_box"] + [v for p in t["corrected_points"] for v in p]
                t_offgrid += max(vals) > 839 or min(vals) < 0
            elif o:
                t_oob_unflagged += 1
            bi_f = scale_factor(source_size(r["id"])[1])
            if (bi_f is not None) != t["mis_scaled"]:
                disagree_bi += 1
                disagree_ids.append(r["id"])
        c.check(all(r["split"] == "train" and r["index"] == r["row_idx"] == i for i, r in enumerate(tr)),
                "every row is split 'train' with extra_info.index == row_idx")
        c.ref("train rows", len(tr), fact(facts, "data.n_train_items")["value"], "facts data.n_train_items")
        c.ref("train rows mis-scaled by the ID rule", t_mis, fact(facts, "audit.mis_scaled.train_rule")["value"],
              "facts audit.mis_scaled.train_rule")
        c.check(f"({100 * t_mis / len(tr):.1f}%)" in fact(facts, "audit.mis_scaled.train_rule")["display"],
                f"train mis-scaled share {100 * t_mis / len(tr):.1f}% (== facts audit.mis_scaled.train_rule display)")
        c.ref("train rows with a released coordinate > 840", t_oob, 2768, f"{NOTES} §0 'Train split'")
        c.ref("train out-of-bounds rows not flagged by the rule", t_oob_unflagged, 0, "every out-of-bounds row is explained")
        c.ref("train mis-scaled rows outside the 840 px grid after correction", t_offgrid, 0, "corrected targets lie in the frame")
        want = {"CT": 1754, "MRI": 507, "Endoscopy": 634, "Dermoscopy": 100, "Ultrasound": 132, "Pathology": 8}
        c.ref("train mis-scaled by modality", dict(sorted(by_mod.items())), dict(sorted(want.items())),
              f"{NOTES} §1.2 'Train mis-scaled (ID rule)' column")
        c.check(disagree_bi == 4 and all(re.match(r"^18B\d+[A-Z]_Block_Region_", i) for i in disagree_ids),
                f"benchmark/build_items.py rule (test-only SICAPv2 pattern) differs on {disagree_bi} train IDs, all "
                f"SICAPv2 tiles with a letter suffix: {sorted(disagree_ids)}")
    else:
        c.info("train metadata dump not found; train-split counts not checked (facts: 3,135/12,309)")
    c()

    # ---------------------------------------------------------------- rows
    tgt_rows: list[list[Any]] = []
    for i, it in enumerate(items):
        f, wh, rb, rp = factors[i], whs[i], prow[i]["box"], prow[i]["points"]
        code = RULE_CODE[rule_names[i]] + ("_1024" if rule_names[i].startswith("IMIS") and f is None else "")
        tgt_rows.append([
            it["item_id"], it["row_idx"], it["parquet_file"], it["parquet_row"], it["modality"], it["group6"],
            it["source_family"], it["source_dataset"], ana.at[i, "volume_group"], b01(f is not None), code,
            wh[0] if wh else "", wh[1] if wh else "", fmt_factor(f[0] if f else None), fmt_factor(f[1] if f else None),
            *rb, *rp[0], *rp[1], *cboxes[i], *cpts[i][0], *cpts[i][1], b01(oob[i]), *mboxes[i],
            f"{ious_r[i]:.4f}", f"{ious_c[i]:.4f}", int(cerr[i]), int(pon_r[i].sum()), b01(pon[i][0]), b01(pon[i][1]),
            b01(passes[i]),
        ])
    leak_rows: list[list[Any]] = []
    for i, it in enumerate(items):
        o = ov.get(it["item_id"])
        leak_rows.append([
            it["item_id"], it["row_idx"], it["modality"], it["group6"], it["source_family"], it["source_dataset"],
            ana.at[i, "volume_group"], it["volume_group"], o["rule"] if o else "", b01(mis[i]),
            *(b01(ana.at[i, f]) for f in CONTAMINATION_FLAGS), *(b01(it[f]) for f in AUDIT_FLAGS),
            *(b01(ana.at[i, s]) for s in SUBSETS_RULE_V), *(b01(it[s]) for s in SUBSETS_AUDIT),
        ])
    c("== Output checks")
    c.check(all(len(r) == len(TARGET_COLUMNS) for r in tgt_rows) and all(len(r) == len(LEAKAGE_COLUMNS) for r in leak_rows),
            f"row widths: {len(TARGET_COLUMNS)} and {len(LEAKAGE_COLUMNS)} columns")
    c.check(not (FORBIDDEN_COLUMNS & set(TARGET_COLUMNS + LEAKAGE_COLUMNS)),
            "no question, prompt, answer, image or mask column")
    queries = {it["query"] for it in items} | {it["prompt_medreasoner"] for it in items}
    cells = {str(v) for r in tgt_rows + leak_rows for v in r}
    c.check(not (queries & cells), "no cell equals a question string")
    c.check(max(len(v) for v in cells) < 200, f"longest cell {max(len(v) for v in cells)} characters (< 200)")

    if c.log.failures:
        c(f"  checks failed: {c.log.failures}; outputs NOT written")
        (out_dir / OUT_LOG).write_text("\n".join(c.log.lines) + "\n", encoding="utf-8")
        print("\n".join(c.log.lines))
        return 1

    def write_csv(name: str, header: list[str], rows: list[list[Any]]) -> str:
        with (out_dir / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
        return sha256_file(out_dir / name)

    h1 = write_csv(OUT_TARGETS, TARGET_COLUMNS, tgt_rows)
    h2 = write_csv(OUT_LEAKAGE, LEAKAGE_COLUMNS, leak_rows)
    c("== Output")
    c(f"  {OUT_TARGETS}  {len(tgt_rows)} rows x {len(TARGET_COLUMNS)} columns  sha256={h1}")
    c(f"  {OUT_LEAKAGE}  {len(leak_rows)} rows x {len(LEAKAGE_COLUMNS)} columns  sha256={h2}")
    c(f"  checks failed: {c.log.failures}")
    (out_dir / OUT_LOG).write_text("\n".join(c.log.lines) + "\n", encoding="utf-8")
    write_sums(out_dir)
    print("\n".join(c.log.lines))
    return 0


def write_sums(out_dir: Path) -> None:
    lines = [f"{sha256_file(out_dir / name)}  {name}" for name in sorted(SUMMED_FILES) if (out_dir / name).is_file()]
    missing = [name for name in SUMMED_FILES if not (out_dir / name).is_file()]
    if missing:
        print(f"warning: not in {OUT_SUMS} (missing): {missing}", file=sys.stderr)
    (out_dir / OUT_SUMS).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parquet-dir", type=Path, default=None,
                    help="folder with test-0000{0,1}-of-00002.parquet (default: $UMRG_PARQUET_DIR or benchmark.gt default)")
    ap.add_argument("--train-rows", type=Path, default=TRAIN_ROWS,
                    help="audit dump of the train split's IDs and released targets (optional; for the train counts)")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--sums-only", action="store_true", help=f"only rewrite {OUT_SUMS} (e.g. after editing README.md)")
    args = ap.parse_args(argv)
    if args.sums_only:
        write_sums(args.out_dir)
        print((args.out_dir / OUT_SUMS).read_text(encoding="utf-8"), end="")
        return 0
    return build(args.parquet_dir, args.train_rows, args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
