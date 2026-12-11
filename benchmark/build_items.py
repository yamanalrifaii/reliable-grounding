"""Regenerate ``benchmark/items.jsonl`` and ``benchmark/build_log.txt``.

Inputs (read only):

- the two U-MRG-14K test parquet shards (``--parquet-dir``, default ``$UMRG_PARQUET_DIR`` or
  :data:`benchmark.gt.DEFAULT_PARQUET_DIR`);
- the audit's per-item flag table ``umrg_test_item_flags.csv`` (``--flags-csv``), which supplies
  source family/dataset, volume group and every contamination / clean-subset flag;
- optionally a directory holding the audit's ``clean_subsets.json`` (``--meta-dir``; default: the
  first of :data:`META_DIR_CANDIDATES` that has it) for an independent cross-check of the flags.
  Without it the build still succeeds and writes the same ``items.jsonl``; its log then says
  ``meta dir: not used`` and lacks the two ``clean_subsets.json`` check lines.

Target correction. For 647 test items the released ``bbox_2d`` / ``point_2d`` equal the
mask-consistent coordinates multiplied per axis by ``(1024 / W, 1024 / H)``, where ``W x H`` is the
source image size. The size comes from the ID:

- IMIS-Bench names carry the source shape as a tuple ``(K, H, W, 1)``, e.g.
  ``x___ct_train_1001_325.(7, 512, 512, 1)_...`` or ``160.(1, 288, 384, 1)_polyp_000.png``;
  ``W = H = 1024`` gives factor 1 (68 items, released targets already correct);
- EndoVis ``seq_<n>_frame<m>_...``: 512 x 512 (factor 2.0 x 2.0);
- PH2 ``IMD<nnn>_...``: 768 x 560 (factor 1.333 x 1.829);
- SICAPv2 tile ``<nn>B<...>_Block_Region_...``: 512 x 512 (factor 2.0 x 2.0).

The corrected target is ``released / factor`` per axis, rounded half-up to the integer pixel grid
of the 840 x 840 image (the release's own convention). Every item is then checked against its GT
mask: the box against the mask's inclusive tight box (IoU >= 0.9, or every corner within 2 px for
targets too small for IoU to be meaningful), and each point for lying on the mask. Failures are
listed in the build log and are **not** altered.

Usage (from the project root)::

    .venv/bin/python -I -m benchmark.build_items            # defaults
    .venv/bin/python -I -m benchmark.build_items --parquet-dir DIR --flags-csv CSV --meta-dir DIR

Exit status is 1 if any expected count or consistency check fails (the log is still written).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from benchmark.gt import decode_mask_png, parquet_dir, test_shards
from benchmark.items import (
    CLEAN_FLAGS,
    CONTAMINATION_FLAGS,
    GROUP6,
    GROUP6_ORDER,
    IMAGE_SIZE,
    ITEM_FIELDS,
)
from benchmark.metrics import box_iou, tight_box

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_FLAGS_CSV = Path(
    "data/audit_notes/umrg_test_item_flags.csv"
)
DEFAULT_META_DIR = PACKAGE_DIR.parent / "data" / "umrg14k" / "meta"
META_FILE = "clean_subsets.json"
META_DIR_CANDIDATES: tuple[Path, ...] = (DEFAULT_FLAGS_CSV.parent, DEFAULT_META_DIR)
"""Default places for :data:`META_FILE`, in order: next to the flags CSV (durable, if copied there),
then the project's persistent copy of the audit ``meta/`` directory (``data/umrg14k/meta``)."""

EXPECTED_TOTAL = 2480
EXPECTED_MIS_SCALED = 647
EXPECTED_SHARED_STRICT = (774, 349)  # items, volume groups (audit notes, Sec. 3d)
EXPECTED_MIS_SCALED_IN_SHARED = 90
BOX_IOU_MIN = 0.9
CORNER_TOL_PX = 2

IMIS_TUPLE = re.compile(r"\.\((\d+), (\d+), (\d+), (\d+)\)")
ENDOVIS_SEQ = re.compile(r"^seq_\d+_frame\d+")
PH2_ID = re.compile(r"^IMD\d+_")
SICAP_TILE = re.compile(r"^\d\dB\d+_Block_Region_")

FAMILY_SOURCE_WH: dict[str, tuple[int, int]] = {
    "EndoVis seq_*": (512, 512),
    "PH2 IMD*": (768, 560),
    "SICAPv2 tile": (512, 512),
}


# --------------------------------------------------------------------------- scale rule
def source_size(item_id: str) -> tuple[str, tuple[int, int] | None]:
    """Return ``(rule name, (W, H))`` for the ID, or ``("none", None)`` if no size rule applies."""
    m = IMIS_TUPLE.search(item_id)
    if m:
        _k, h, w, _c = (int(g) for g in m.groups())
        return "IMIS shape tuple (K,H,W,1)", (w, h)
    if ENDOVIS_SEQ.match(item_id):
        return "EndoVis seq_*", FAMILY_SOURCE_WH["EndoVis seq_*"]
    if PH2_ID.match(item_id):
        return "PH2 IMD*", FAMILY_SOURCE_WH["PH2 IMD*"]
    if SICAP_TILE.match(item_id):
        return "SICAPv2 tile", FAMILY_SOURCE_WH["SICAPv2 tile"]
    return "none", None


def scale_factor(source_wh: tuple[int, int] | None) -> tuple[float, float] | None:
    """``(1024 / W, 1024 / H)``, or ``None`` when there is no size rule or the factor is 1."""
    if source_wh is None:
        return None
    w, h = source_wh
    if (w, h) == (1024, 1024):
        return None
    return 1024.0 / w, 1024.0 / h


def default_meta_dir() -> Path | None:
    """First directory of :data:`META_DIR_CANDIDATES` that holds :data:`META_FILE`, else ``None``."""
    return next((d for d in META_DIR_CANDIDATES if (d / META_FILE).is_file()), None)


def _round_half_up(v: float) -> int:
    return int(math.floor(v + 0.5))


def correct_box(box: Sequence[float], factor: tuple[float, float] | None) -> list[int]:
    """Undo the per-axis scale: ``[x1/sx, y1/sy, x2/sx, y2/sy]`` rounded half-up."""
    if factor is None:
        return [int(v) for v in box]
    sx, sy = factor
    return [_round_half_up(box[0] / sx), _round_half_up(box[1] / sy),
            _round_half_up(box[2] / sx), _round_half_up(box[3] / sy)]


def correct_points(points: Sequence[Sequence[float]], factor: tuple[float, float] | None) -> list[list[int]]:
    """Undo the per-axis scale on each ``[x, y]`` point, rounded half-up."""
    if factor is None:
        return [[int(x), int(y)] for x, y in points]
    sx, sy = factor
    return [[_round_half_up(x / sx), _round_half_up(y / sy)] for x, y in points]


def points_on_mask(points: Sequence[Sequence[int]], mask: np.ndarray) -> list[bool]:
    """Whether each integer point ``[x, y]`` is inside the image and on a foreground pixel."""
    h, w = mask.shape
    return [bool(0 <= x < w and 0 <= y < h and mask[y, x]) for x, y in points]


def corner_error(box: Sequence[float], ref: Sequence[float]) -> float:
    return float(max(abs(a - b) for a, b in zip(box, ref)))


# --------------------------------------------------------------------------- logging
@dataclass
class Log:
    """Collects the build log; ``check`` lines carry [OK] or [FAIL]."""

    lines: list[str] = field(default_factory=list)
    failures: int = 0

    def __call__(self, text: str = "") -> None:
        self.lines.append(text)

    def check(self, ok: bool, text: str) -> None:
        self.lines.append(f"[{'OK' if ok else 'FAIL'}] {text}")
        if not ok:
            self.failures += 1

    def table(self, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
        rows = [[str(c) for c in r] for r in rows]
        widths = [max(len(str(h)), *(len(r[i]) for r in rows)) if rows else len(str(h))
                  for i, h in enumerate(header)]
        self.lines.append("  " + "  ".join(str(h).ljust(w) for h, w in zip(header, widths)))
        for r in rows:
            self.lines.append("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- reading
@dataclass
class ParquetRow:
    parquet_file: str
    parquet_row: int
    item_id: str
    index: int
    prompt: str
    problem: str
    modality: str
    health: str | None
    category: str
    supercategory: str
    split: str
    released: dict[str, Any]
    mask: np.ndarray
    image_size: tuple[int, int]


def read_parquet_rows(shards: Sequence[Path]) -> list[ParquetRow]:
    """All test rows in global order. Masks are decoded; images are only sized (header read)."""
    rows: list[ParquetRow] = []
    for shard in shards:
        pf = pq.ParquetFile(shard)
        row_in_shard = 0
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["prompt", "reward_model", "extra_info", "masks", "images"])
            prompts = t.column("prompt").to_pylist()
            rewards = t.column("reward_model").to_pylist()
            extras = t.column("extra_info").to_pylist()
            masks = t.column("masks").to_pylist()
            images = t.column("images").to_pylist()
            for p, r, e, m, im in zip(prompts, rewards, extras, masks, images):
                if len(p) != 1 or p[0]["role"] != "user":
                    raise ValueError(f"{e['id']}: unexpected prompt structure {p!r}")
                with Image.open(io.BytesIO(im[0]["bytes"])) as img:
                    size = img.size
                rows.append(ParquetRow(
                    parquet_file=shard.name,
                    parquet_row=row_in_shard,
                    item_id=e["id"], index=int(e["index"]), prompt=p[0]["content"],
                    problem=e["problem"], modality=e["modal"], health=e.get("health"),
                    category=e["category"], supercategory=e["supercategory"], split=e["split"],
                    released=json.loads(r["ground_truth"]), mask=decode_mask_png(m[0]["bytes"]),
                    image_size=size,
                ))
                row_in_shard += 1
    return rows


def _parse_box(s: str) -> list[int]:
    return [int(v) for v in json.loads(s)]


# --------------------------------------------------------------------------- build
def build(parquet_directory: Path, flags_csv: Path, meta_dir: Path | None, out_dir: Path) -> int:
    log = Log()
    log("U-MRG-14K corrected test benchmark -- build log")
    log("Generated by benchmark/build_items.py. Deterministic: rerunning on the same inputs")
    log("reproduces items.jsonl and this log byte for byte (no timestamps).")
    log()

    shards = test_shards(parquet_directory)
    log("== Inputs")
    log("Dataset: HF zzzyzh/U_MRG_14k, revision c09466bec193fc4600d1cfacde3e15918ba7e2a4 (audit).")
    for s in shards:
        log(f"  {s.name}  sha256={_sha256(s)}  rows={pq.ParquetFile(s).metadata.num_rows}")
    log(f"  flags CSV: {flags_csv.name}  sha256={_sha256(flags_csv)}")
    log(f"  meta dir: {META_FILE + ' present' if meta_dir and (meta_dir / META_FILE).is_file() else 'not used'}")
    log()

    rows = read_parquet_rows(shards)
    flags = pd.read_csv(flags_csv)
    n = len(rows)

    log("== Integrity checks")
    log.check(n == EXPECTED_TOTAL, f"test rows: {n} (expected {EXPECTED_TOTAL})")
    ids = [r.item_id for r in rows]
    log.check(len(set(ids)) == n, f"unique item ids: {len(set(ids))}/{n}")
    log.check(all(r.index == i for i, r in enumerate(rows)), "extra_info.index == global row_idx for every row")
    log.check(all(r.split == "test" for r in rows), "extra_info.split == 'test' for every row")
    log.check(len(flags) == n and list(flags["row_idx"]) == list(range(n)) and list(flags["id"]) == ids,
              "flags CSV rows align with parquet rows (row_idx, id)")
    for col, attr in (("modality", "modality"), ("category", "category"), ("supercategory", "supercategory")):
        agree = sum(getattr(r, attr) == v for r, v in zip(rows, flags[col]))
        log.check(agree == n, f"flags CSV {col} == parquet extra_info: {agree}/{n}")
    same_prompt = sum(r.prompt == r.problem for r in rows)
    log.check(same_prompt == n, f"prompt[0].content == extra_info.problem: {same_prompt}/{n} "
                                "(so query == prompt_medreasoner for every item)")
    sizes = collections.Counter(r.image_size for r in rows)
    log.check(set(sizes) == {(IMAGE_SIZE, IMAGE_SIZE)}, f"image sizes: {dict(sizes)}")
    mshape = collections.Counter(r.mask.shape for r in rows)
    empty = sum(int(not r.mask.any()) for r in rows)
    log.check(set(mshape) == {(IMAGE_SIZE, IMAGE_SIZE)} and empty == 0,
              f"GT masks: shapes {dict(mshape)}, binary {{0,255}} (decoder-enforced), empty {empty}")
    unknown_mod = sorted({r.modality for r in rows} - set(GROUP6))
    log.check(not unknown_mod, f"every modality maps to a group6 cell (unmapped: {unknown_mod})")
    log()

    # ---- targets
    items: list[dict[str, Any]] = []
    rule_names: list[str] = []
    released_corner_err: list[float] = []
    box_exceptions: list[str] = []
    point_exceptions: list[str] = []
    for i, (r, f) in enumerate(zip(rows, flags.itertuples(index=False))):
        rule, wh = source_size(r.item_id)
        factor = scale_factor(wh)
        rb = [int(v) for v in r.released["bbox_2d"]]
        rp = [[int(x), int(y)] for x, y in r.released["point_2d"]]
        if len(rb) != 4 or len(rp) != 2:
            raise ValueError(f"{r.item_id}: malformed released target {r.released!r}")
        cb = correct_box(rb, factor)
        cp = correct_points(rp, factor)
        mb = tight_box(r.mask)
        assert mb is not None
        iou = box_iou(cb, mb)
        cerr = corner_error(cb, mb)
        on = points_on_mask(cp, r.mask)
        released_corner_err.append(corner_error(rb, mb))
        rule_names.append(rule)
        if iou < BOX_IOU_MIN:
            kind = "within 2 px (small target)" if cerr <= CORNER_TOL_PX else "INCONSISTENT"
            box_exceptions.append(
                f"  row {i:4d}  {r.item_id}  mis_scaled={factor is not None}  box={cb}  mask_box={mb}  "
                f"IoU={iou:.3f}  max corner err={cerr:.0f}px  -> {kind}")
        if not all(on):
            on_raw = points_on_mask(rp, r.mask)
            point_exceptions.append(
                f"  row {i:4d}  {r.item_id}  mis_scaled={factor is not None}  points={cp}  on_mask={on}  "
                f"released={rp}  released_on_mask={on_raw}  mask_box={mb}  mask_area={int(r.mask.sum())}")
        item: dict[str, Any] = {
            "item_id": r.item_id,
            "row_idx": i,
            "parquet_file": r.parquet_file,
            "parquet_row": r.parquet_row,
            "modality": r.modality,
            "group6": GROUP6[r.modality],
            "supercategory": r.supercategory,
            "category": r.category,
            "source_family": f.source_family,
            "source_dataset": f.source_dataset,
            "volume_group": f.volume_group,
            "health": r.health,
            "query": r.problem,
            "prompt_medreasoner": r.prompt,
            "gt_box": cb,
            "gt_points": cp,
            "gt_box_released": rb,
            "gt_points_released": rp,
            "mis_scaled": factor is not None,
            "scale_factor": list(factor) if factor is not None else None,
            "source_wh": list(wh) if wh is not None else None,
            "gt_box_from_mask": mb,
            "mask_area": int(r.mask.sum()),
            "gt_box_iou_mask": round(iou, 4),
            "gt_points_on_mask": on,
        }
        for col in (*CONTAMINATION_FLAGS, *CLEAN_FLAGS):
            item[col] = bool(int(getattr(f, col)))
        items.append({k: item[k] for k in ITEM_FIELDS})

    df = pd.DataFrame(items)
    mis = df["mis_scaled"].to_numpy()
    census = np.array(released_corner_err) > CORNER_TOL_PX
    csv_mis = flags["mis_scaled"].astype(bool).to_numpy()

    log("== Target correction")
    log.check(int(mis.sum()) == EXPECTED_MIS_SCALED,
              f"mis_scaled by the ID rule: {int(mis.sum())} (expected {EXPECTED_MIS_SCALED}, "
              f"{100 * mis.mean():.1f}%)")
    log.check(bool((mis == census).all()),
              f"ID rule == mask census (released box corner > {CORNER_TOL_PX} px from mask tight box): "
              f"{int((mis != census).sum())} disagreements")
    log.check(bool((mis == csv_mis).all()), f"ID rule == flags CSV mis_scaled: {int((mis != csv_mis).sum())} disagreements")
    fx = np.array([it["scale_factor"][0] for it in items if it["mis_scaled"]])
    fy = np.array([it["scale_factor"][1] for it in items if it["mis_scaled"]])
    fit_x = flags.loc[mis, "fitted_sx"].to_numpy()
    fit_y = flags.loc[mis, "fitted_sy"].to_numpy()
    dev = np.maximum(np.abs(fit_x / fx - 1), np.abs(fit_y / fy - 1))
    log.check(float(dev.max()) <= 0.03,
              f"rule factor vs least-squares factor fitted to box corners (CSV fitted_sx/sy): max relative "
              f"deviation {100 * dev.max():.2f}%, median {100 * np.median(dev):.2f}% (tolerance 3%)")
    log("Mis-scaled items by rule and source size W x H -> factor (1024/W, 1024/H):")
    by_rule = collections.Counter(
        (rule_names[i], tuple(it["source_wh"])) for i, it in enumerate(items) if it["mis_scaled"])
    log.table(["rule", "W x H", "factor sx x sy", "items"],
              [[rn, f"{w}x{h}", f"{1024 / w:.4f} x {1024 / h:.4f}", c]
               for (rn, (w, h)), c in sorted(by_rule.items(), key=lambda kv: (-kv[1], kv[0]))])
    n1024 = sum(1 for i, it in enumerate(items) if rule_names[i].startswith("IMIS") and not it["mis_scaled"])
    log(f"IMIS items with a 1024x1024 source (factor 1, left unchanged): {n1024}")
    log("Worked examples (released -> corrected, mask tight box):")
    for prefix in ("x___ct_train_1001_325.", "160.(1, 288, 384, 1)", "IMD389_", "seq_6_frame174_prograsp", "16B0022615"):
        ex = next((it for it in items if it["item_id"].startswith(prefix)), None)
        if ex is not None:
            log(f"  {ex['item_id']}  W x H={ex['source_wh']}  box {ex['gt_box_released']} -> {ex['gt_box']}  "
                f"(mask {ex['gt_box_from_mask']}, IoU {ex['gt_box_iou_mask']})  points {ex['gt_points_released']} -> {ex['gt_points']}")
    log()

    ious = df["gt_box_iou_mask"].to_numpy()
    ok_box = (ious >= BOX_IOU_MIN) | np.array(
        [corner_error(it["gt_box"], it["gt_box_from_mask"]) <= CORNER_TOL_PX for it in items])
    log("== Verification of corrected targets against the GT masks")
    log.check(bool((ious[mis] >= BOX_IOU_MIN).all()),
              f"mis-scaled items, corrected box IoU vs mask tight box >= {BOX_IOU_MIN}: "
              f"{int((ious[mis] >= BOX_IOU_MIN).sum())}/{int(mis.sum())} "
              f"(min {ious[mis].min():.3f}, median {np.median(ious[mis]):.3f})")
    cerr_mis = np.array([corner_error(it["gt_box"], it["gt_box_from_mask"]) for it in items if it["mis_scaled"]])
    log(f"  mis-scaled items, max corner error after correction: max {cerr_mis.max():.0f} px, "
        f"mean {cerr_mis.mean():.2f} px")
    log(f"  unchanged items, released box IoU vs mask tight box: >= {BOX_IOU_MIN} for "
        f"{int((ious[~mis] >= BOX_IOU_MIN).sum())}/{int((~mis).sum())} (min {ious[~mis].min():.3f}, "
        f"median {np.median(ious[~mis]):.3f})")
    log.check(bool(ok_box.all()),
              f"all items: box IoU >= {BOX_IOU_MIN} or every corner within {CORNER_TOL_PX} px of the mask "
              f"tight box: {int(ok_box.sum())}/{n}")
    pts = np.array([it["gt_points_on_mask"] for it in items])
    log(f"  points on mask, mis-scaled items: {int(pts[mis].sum())}/{2 * int(mis.sum())} corrected "
        f"(released: {sum(sum(points_on_mask(it['gt_points_released'], r.mask)) for it, r in zip(items, rows) if it['mis_scaled'])})")
    # cross-check against the audit's method: fitted (least-squares) factors and Python round()
    fitted_on, fitted_miss = 0, []
    for it, r, f in zip(items, rows, flags.itertuples(index=False)):
        if it["mis_scaled"]:
            q = [[int(round(x / f.fitted_sx)), int(round(y / f.fitted_sy))] for x, y in it["gt_points_released"]]
            on_f = points_on_mask(q, r.mask)
            fitted_on += sum(on_f)
            if not all(on_f):
                fitted_miss.append(f"{it['item_id']} released {it['gt_points_released']} / fitted "
                                   f"({f.fitted_sx}, {f.fitted_sy}) -> {q}; exact rule -> {it['gt_points']}")
    log(f"  audit method (CSV fitted factors, Python round): {fitted_on}/{2 * int(mis.sum())} on mask; "
        f"misses, all removed by the exact rule factor: {fitted_miss or 'none'}")
    log(f"  points on mask, unchanged items: {int(pts[~mis].sum())}/{2 * int((~mis).sum())}")
    log(f"  items with both points on the mask: {int(pts.all(axis=1).sum())}/{n}")
    same_pts = sum(1 for it in items if it["gt_points"][0] == it["gt_points"][1])
    log(f"  items whose two GT points coincide (pDice is then 0 for any prediction): {same_pts}")
    log()

    # ---- flags
    log("== Contamination flags and clean subsets")
    b = {c: df[c].to_numpy() for c in (*CONTAMINATION_FLAGS, *CLEAN_FLAGS)}
    definitions = {
        "clean_MedReasoner": ~b["umrg_train_same_volume"] & ~b["lingshu_source_dataset"],
        "clean_MedPLIB": ~b["mecovqa_same_volume"],
        "clean_BiomedParse": ~b["biomedparse_split_unverified"],
        "clean_UniBiomed": ~b["unibiomed_dataset_exposed"] & ~b["biomedparse_split_unverified"],
    }
    definitions["clean_shared_strict"] = (definitions["clean_MedReasoner"] & definitions["clean_MedPLIB"]
                                          & definitions["clean_BiomedParse"] & definitions["clean_UniBiomed"])
    for c, expect in definitions.items():
        log.check(bool((b[c] == expect).all()), f"{c} == its definition from the exposure flags "
                                                f"({int((b[c] != expect).sum())} disagreements)")
    if meta_dir is not None and (meta_dir / META_FILE).is_file():
        meta = json.loads((meta_dir / META_FILE).read_text())
        mitems = {x["id"]: x for x in meta["items"]}
        mapping = {"umrg_train_same_volume": "umrg_train_samevol", "lingshu_source_dataset": "lingshu_src",
                   "mecovqa_same_volume": "mecovqa_samevol", "mecovqa_exact_image": "mecovqa_exact",
                   "mecovqa_grounding_volume": "mecovqa_grounding_vol",
                   "biomedparse_split_unverified": "bp_unverified", "unibiomed_dataset_exposed": "unibiomed_exposed",
                   "mis_scaled": "misscaled"}
        bad = collections.Counter()
        for it in items:
            mx = mitems.get(it["item_id"])
            if mx is None:
                bad["missing"] += 1
                continue
            for ours, theirs in mapping.items():
                bad[ours] += int(bool(mx[theirs]) != it[ours])
            bad["volume_group"] += int(mx["group"] != it["volume_group"])
        log.check(sum(bad.values()) == 0 and len(mitems) == n,
                  f"flags and volume groups agree with meta/clean_subsets.json item by item "
                  f"(disagreements: {dict(+bad) or 0})")
        sub = meta["subsets"]["SHARED clean (all of the above)"]
        log.check((sub["n"], sub["groups"]) == (int(b["clean_shared_strict"].sum()),
                                                 int(df.loc[b["clean_shared_strict"], "volume_group"].nunique())),
                  f"shared strict clean matches meta/clean_subsets.json ({sub['n']} / {sub['groups']})")
    shared = df[b["clean_shared_strict"]]
    obs = (len(shared), int(shared["volume_group"].nunique()))
    log.check(obs == EXPECTED_SHARED_STRICT,
              f"shared strict clean: {obs[0]} items / {obs[1]} volume groups (expected "
              f"{EXPECTED_SHARED_STRICT[0]} / {EXPECTED_SHARED_STRICT[1]})")
    log.check(int(shared["mis_scaled"].sum()) == EXPECTED_MIS_SCALED_IN_SHARED,
              f"mis-scaled items inside shared strict clean: {int(shared['mis_scaled'].sum())} "
              f"(expected {EXPECTED_MIS_SCALED_IN_SHARED})")
    log()

    # ---- counts
    log("== Counts by modality (items / volume groups)")
    mods = list(df["modality"].value_counts().index)
    log.table(["modality", "group6", "items", "groups", "mis_scaled", "U-MRG-train leak", "MeCoVQA same vol",
               "shared clean", "shared groups"],
              [[m, GROUP6[m], int((df.modality == m).sum()), df.loc[df.modality == m, "volume_group"].nunique(),
                int(df.loc[df.modality == m, "mis_scaled"].sum()),
                int(df.loc[df.modality == m, "umrg_train_same_volume"].sum()),
                int(df.loc[df.modality == m, "mecovqa_same_volume"].sum()),
                int(shared.modality.eq(m).sum()), shared.loc[shared.modality == m, "volume_group"].nunique()]
               for m in mods] + [["all", "", n, df.volume_group.nunique(), int(mis.sum()),
                                  int(b["umrg_train_same_volume"].sum()), int(b["mecovqa_same_volume"].sum()),
                                  len(shared), shared.volume_group.nunique()]])
    log()
    log("== Mis-scaled by source family")
    log.table(["source_family", "items", "mis_scaled"],
              [[fam, int((df.source_family == fam).sum()), int(df.loc[df.source_family == fam, "mis_scaled"].sum())]
               for fam in df["source_family"].value_counts().index])
    log()
    log("== Clean subsets per model (items / volume groups), by group6 cell")
    subsets = {"full test": np.ones(n, bool), **{c: b[c] for c in CLEAN_FLAGS}}
    log.table(["subset", "items", "groups", *GROUP6_ORDER, "mis_scaled"],
              [[name, int(m.sum()), df.loc[m, "volume_group"].nunique(),
                *[f"{int((m & (df.group6 == g).to_numpy()).sum())}/"
                  f"{df.loc[m & (df.group6 == g).to_numpy(), 'volume_group'].nunique()}" for g in GROUP6_ORDER],
                int((m & mis).sum())] for name, m in subsets.items()])
    log("  clean_MedReasoner = not U-MRG-train same volume and not a Lingshu source dataset;")
    log("  clean_MedPLIB = not MeCoVQA same volume/patient/image; clean_BiomedParse = BiomedParse split verified;")
    log("  clean_UniBiomed = clean_BiomedParse and not WORD/autoPET/KiTS; clean_shared_strict = AND of the four.")
    log("  LISA-7B: no exposure found, all 2,480 items clean. Citrus-V: training data not enumerable, no subset.")
    log()
    log("== Exposure flag counts")
    log.table(["flag", "items"], [[c, int(b[c].sum())] for c in CONTAMINATION_FLAGS])
    log()
    log("== health field (extra_info.health, copied verbatim)")
    log.table(["health", "items"], sorted(collections.Counter(df["health"]).items()))
    log()

    log("== Exceptions (reported, not fixed)")
    log(f"Boxes with IoU < {BOX_IOU_MIN} vs the mask tight box: {len(box_exceptions)}")
    for line in box_exceptions:
        log(line)
    log(f"Items with a GT point off the mask: {len(point_exceptions)}")
    for line in point_exceptions:
        log(line)
    log()

    # ---- write
    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = out_dir / "items.jsonl"
    payload = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    items_path.write_text(payload, encoding="utf-8")
    log("== Output")
    log(f"  items.jsonl  {len(items)} lines  sha256={hashlib.sha256(payload.encode('utf-8')).hexdigest()}")
    log(f"  checks failed: {log.failures}")
    (out_dir / "build_log.txt").write_text("\n".join(log.lines) + "\n", encoding="utf-8")
    print("\n".join(log.lines))
    return 1 if log.failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parquet-dir", type=Path, default=None,
                    help="directory with test-0000{0,1}-of-00002.parquet (default: $UMRG_PARQUET_DIR or built-in)")
    ap.add_argument("--flags-csv", type=Path, default=DEFAULT_FLAGS_CSV)
    ap.add_argument("--meta-dir", type=Path, default=None,
                    help=f"directory with the audit's {META_FILE} for cross-checks (default: the first of "
                         f"{', '.join(map(str, META_DIR_CANDIDATES))} that has it; skipped if none)")
    ap.add_argument("--out-dir", type=Path, default=PACKAGE_DIR)
    args = ap.parse_args(argv)
    meta = args.meta_dir if args.meta_dir is not None else default_meta_dir()
    if meta is not None and not (meta / META_FILE).is_file():
        print(f"warning: {meta / META_FILE} not found; the {META_FILE} cross-check is skipped", file=sys.stderr)
        meta = None
    return build(args.parquet_dir or parquet_dir(), args.flags_csv, meta, args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
