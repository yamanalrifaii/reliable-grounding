#!/usr/bin/env python3
"""Correct the mis-scaled U-MRG-14K box/point targets in your own copy of the dataset.

U-MRG-14K (Hugging Face ``zzzyzh/U_MRG_14k``, revision ``c09466bec193fc4600d1cfacde3e15918ba7e2a4``)
stores every image and mask at 840 x 840. For items whose source image was not 1024 x 1024, the
released ``reward_model.ground_truth`` coordinates (``bbox_2d``, ``point_2d``) are the
mask-consistent coordinates multiplied per axis by ``(1024 / W, 1024 / H)``, where ``W x H`` is the
source image size. The size can be read from the item ID (``extra_info.id``), so this script undoes
the scale from the IDs alone:

    corrected = round_half_up(released / (1024 / W))   for x,   round_half_up(released / (1024 / H))   for y

Rules (W x H from the ID; first match wins):

    rule code               ID pattern                                   W x H             factor
    imis_shape_tuple        IMIS-Bench shape tuple ".(K, H, W, 1)"       from the tuple    1024/W x 1024/H
    imis_shape_tuple_1024   same, with W = H = 1024                      1024 x 1024       1 (unchanged)
    endovis_seq             "seq_<n>_frame<m>..."                        512 x 512         2 x 2
    ph2_imd                 "IMD<nnn>_..."                               768 x 560         1.333 x 1.829
    sicapv2_tile            "<nn>B<digits>[letter]_Block_Region_..."     512 x 512         2 x 2
    none                    anything else (BiomedParse-, SA-Med2D-style) -                 1 (unchanged)

These are the rules of ``benchmark/build_items.py`` in the reliable-grounding project, with the
same floating-point arithmetic, so on the test split this script reproduces that build's 647
corrections exactly. The SICAPv2 pattern accepts an optional letter after the digits
(``18B0002930B_...``): such tiles occur only in the train split (4 of its 8 tiles).

What it reads and writes. It reads the parquet shards you downloaded (``<split>-*-of-*.parquet``)
and writes, on your machine only:

* ``--out CSV``: one row per dataset row, with the released and corrected targets, the rule and
  the factor. It holds item IDs and coordinates only: no question text, no images, no masks.
* ``--write-parquet DIR`` (optional): corrected copies of the shards, identical to the input except
  ``reward_model.ground_truth`` of the mis-scaled rows (same JSON layout as the release). These
  copies contain the dataset's images and masks: keep them local and do not redistribute them.
* ``--verify-masks`` (optional): decodes each GT mask (``masks[0]``) and checks the corrected
  box against the mask's inclusive tight box (IoU >= 0.9, or every corner within 2 px) and each
  corrected point for lying on the mask; it also checks that the ID rule flags exactly the rows
  whose released box is more than 2 px from the mask box. Needs numpy and Pillow.

Apply the rule once, to the released targets. Because it works from IDs, running it on an
already-corrected copy would divide again; the script refuses when none of the flagged rows has a
released coordinate above 840 (on the release most of them do), unless ``--force`` is given.

Usage::

    # 1. your own copy of the pinned revision (train: 8 shards, 3.6 GB)
    hf download zzzyzh/U_MRG_14k --repo-type dataset \\
        --revision c09466bec193fc4600d1cfacde3e15918ba7e2a4 --include "data/train-*" --local-dir U_MRG_14k
    #    (older huggingface_hub: huggingface-cli download ... with the same arguments)

    # 2. corrected targets
    python3 correct_train_targets.py --parquet-dir U_MRG_14k/data --out corrected_train_targets.csv
    python3 correct_train_targets.py --parquet-dir U_MRG_14k/data --out corrected_train_targets.csv \\
        --verify-masks --write-parquet U_MRG_14k_corrected/data

Expected on the pinned revision: train 12,309 rows, 3,135 mis-scaled (25.5%); test 2,480 rows,
647 mis-scaled (26.1%). Exit status 1 if a structural check fails, a corrected coordinate of a
mis-scaled row falls outside the 840 x 840 pixel grid, or (with --verify-masks) a mask check
fails; 0 otherwise. Count differences from the pinned revision are reported as warnings.

Requirements: Python >= 3.9 and pyarrow (numpy and Pillow for --verify-masks).
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

DATASET = "zzzyzh/U_MRG_14k"
REVISION = "c09466bec193fc4600d1cfacde3e15918ba7e2a4"
IMAGE_SIZE = 840
OOB_LIMIT = 840  # "out of bounds": any coordinate > 840 (the audit's definition)
BOX_IOU_MIN = 0.9
CORNER_TOL_PX = 2

#: sha256 of the shards at REVISION (Hugging Face LFS object ids, data/ folder).
EXPECTED_SHA256 = {
    "test-00000-of-00002.parquet": "a57d5dda129bfa9cf885347bb5866f9016011c52777df1e488c4b9bf3b8328cf",
    "test-00001-of-00002.parquet": "e7591a9d44e4a3e0b1a91627b1271d0ee7709610a6c43cb92be6597df969635a",
    "train-00000-of-00008.parquet": "e673837212087e773ba3131fb356dafd558f12ceab0bce23006ec5fe59a471e8",
    "train-00001-of-00008.parquet": "6589d3d858608c2d294bb416cec0de73ee3f2c14761af8caded61a911c5432e8",
    "train-00002-of-00008.parquet": "906a156ff823965dc6c12f9c696122a5213213b18d54a238e5fbc8af1ca75bcc",
    "train-00003-of-00008.parquet": "45f30122590e50ace3f707f27fcefcebdd29934177c5469a122a4fa9af4bbb32",
    "train-00004-of-00008.parquet": "24c167c033ed58bae2bcf7bc282f86321c71edaf4e567e2e85d6b46953755d8a",
    "train-00005-of-00008.parquet": "d377ac5767d579b93cdc3027065a5c0ae4cdea67d1022e7b589f94605144d1f2",
    "train-00006-of-00008.parquet": "0baa3abb17a6729aea843bed414c128f1e495688d88f09aa1f01bbc5d1066752",
    "train-00007-of-00008.parquet": "a7fb6c43f23e29f11e29f2058f4b199fb2ac86db4da1d79109765d68eb4cef74",
}
#: rows and mis-scaled rows per split at REVISION (audit; reliable-grounding paper/facts.json).
EXPECTED_COUNTS = {"train": (12309, 3135), "test": (2480, 647)}

IMIS_TUPLE = re.compile(r"\.\((\d+), (\d+), (\d+), (\d+)\)")
ENDOVIS_SEQ = re.compile(r"^seq_\d+_frame\d+")
PH2_ID = re.compile(r"^IMD\d+_")
SICAP_TILE = re.compile(r"^\d\dB\d+[A-Z]?_Block_Region_")
FAMILY_SOURCE_WH = {"endovis_seq": (512, 512), "ph2_imd": (768, 560), "sicapv2_tile": (512, 512)}

TARGET_COLUMNS = [
    "released_x1", "released_y1", "released_x2", "released_y2",
    "released_p1_x", "released_p1_y", "released_p2_x", "released_p2_y",
    "corrected_x1", "corrected_y1", "corrected_x2", "corrected_y2",
    "corrected_p1_x", "corrected_p1_y", "corrected_p2_x", "corrected_p2_y",
]
CSV_COLUMNS = [
    "row_idx", "item_id", "parquet_file", "parquet_row", "modality", "mis_scaled", "rule",
    "source_w", "source_h", "sx", "sy", *TARGET_COLUMNS, "released_out_of_bounds", "corrected_out_of_bounds",
]
MASK_COLUMNS = [
    "mask_x1", "mask_y1", "mask_x2", "mask_y2", "released_box_iou_mask", "corrected_box_iou_mask",
    "corrected_corner_err_px", "corrected_p1_on_mask", "corrected_p2_on_mask", "mask_check_pass",
]


# --------------------------------------------------------------------------- the rule
def source_size(item_id: str) -> tuple[str, Optional[tuple[int, int]]]:
    """``(rule code, (W, H))`` for an item ID, or ``("none", None)`` when no size rule applies."""
    m = IMIS_TUPLE.search(item_id)
    if m:
        _k, h, w, _c = (int(g) for g in m.groups())
        return ("imis_shape_tuple_1024" if (w, h) == (1024, 1024) else "imis_shape_tuple"), (w, h)
    if ENDOVIS_SEQ.match(item_id):
        return "endovis_seq", FAMILY_SOURCE_WH["endovis_seq"]
    if PH2_ID.match(item_id):
        return "ph2_imd", FAMILY_SOURCE_WH["ph2_imd"]
    if SICAP_TILE.match(item_id):
        return "sicapv2_tile", FAMILY_SOURCE_WH["sicapv2_tile"]
    return "none", None


def scale_factor(source_wh: Optional[tuple[int, int]]) -> Optional[tuple[float, float]]:
    """``(1024 / W, 1024 / H)``, or ``None`` when there is no size rule or the factor is 1."""
    if source_wh is None or tuple(source_wh) == (1024, 1024):
        return None
    w, h = source_wh
    return 1024.0 / w, 1024.0 / h


def _round_half_up(v: float) -> int:
    return int(math.floor(v + 0.5))


def correct_box(box: Sequence[float], factor: Optional[tuple[float, float]]) -> list[int]:
    """``[x1/sx, y1/sy, x2/sx, y2/sy]`` rounded half-up (unchanged when ``factor`` is None)."""
    if factor is None:
        return [int(v) for v in box]
    sx, sy = factor
    return [_round_half_up(box[0] / sx), _round_half_up(box[1] / sy),
            _round_half_up(box[2] / sx), _round_half_up(box[3] / sy)]


def correct_points(points: Sequence[Sequence[float]], factor: Optional[tuple[float, float]]) -> list[list[int]]:
    """Each ``[x, y]`` divided by ``(sx, sy)`` and rounded half-up (unchanged when ``factor`` is None)."""
    if factor is None:
        return [[int(x), int(y)] for x, y in points]
    sx, sy = factor
    return [[_round_half_up(x / sx), _round_half_up(y / sy)] for x, y in points]


def correct_target(item_id: str, released: dict[str, Any]) -> dict[str, Any]:
    """Apply the rule to one released target ``{"bbox_2d": [...], "point_2d": [[..], [..]]}``."""
    box = [int(v) for v in released["bbox_2d"]]
    pts = [[int(x), int(y)] for x, y in released["point_2d"]]
    if len(box) != 4 or len(pts) != 2:
        raise ValueError(f"{item_id}: malformed released target {released!r}")
    rule, wh = source_size(item_id)
    factor = scale_factor(wh)
    return {
        "rule": rule, "source_wh": wh, "factor": factor, "mis_scaled": factor is not None,
        "released_box": box, "released_points": pts,
        "corrected_box": correct_box(box, factor), "corrected_points": correct_points(pts, factor),
    }


def out_of_bounds(box: Sequence[int], points: Sequence[Sequence[int]], limit: int = OOB_LIMIT) -> bool:
    return any(v > limit for v in box) or any(v > limit for p in points for v in p)


def ground_truth_json(box: Sequence[int], points: Sequence[Sequence[int]]) -> str:
    """The release's ``reward_model.ground_truth`` layout (``json.dumps`` with default separators)."""
    return json.dumps({"bbox_2d": [int(v) for v in box], "point_2d": [[int(x), int(y)] for x, y in points]})


# --------------------------------------------------------------------------- mask checks
def tight_box(mask) -> Optional[list[int]]:
    import numpy as np

    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """MedReasoner's ``compute_iou`` (eval/utils.py L32-L40 at 920fc2cf): continuous, no +1, +1e-6."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / (union + 1e-6))


def points_on_mask(points: Sequence[Sequence[int]], mask) -> list[bool]:
    h, w = mask.shape
    return [bool(0 <= x < w and 0 <= y < h and mask[y, x]) for x, y in points]


def decode_mask(png: bytes):
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(png)) as im:
        arr = np.asarray(im.convert("L"))
    return arr > 127


def mask_check(target: dict[str, Any], mask) -> dict[str, Any]:
    mb = tight_box(mask)
    if mb is None:
        return {"mask_box": None, "released_iou": 0.0, "corrected_iou": 0.0, "corner_err": float("inf"),
                "points_on": [False, False], "released_corner_err": float("inf"), "pass": False}
    cb, rb = target["corrected_box"], target["released_box"]
    corner = max(abs(a - b) for a, b in zip(cb, mb))
    iou = box_iou(cb, mb)
    on = points_on_mask(target["corrected_points"], mask)
    return {"mask_box": mb, "released_iou": box_iou(rb, mb), "corrected_iou": iou, "corner_err": corner,
            "points_on": on, "released_corner_err": max(abs(a - b) for a, b in zip(rb, mb)),
            "pass": bool((iou >= BOX_IOU_MIN or corner <= CORNER_TOL_PX) and all(on))}


# --------------------------------------------------------------------------- reading
def find_shards(parquet_dir: Path, split: str) -> list[Path]:
    for d in (parquet_dir, parquet_dir / "data"):
        shards = sorted(d.glob(f"{split}-*-of-*.parquet"))
        if shards:
            return shards
    raise FileNotFoundError(f"no {split}-*-of-*.parquet shards in {parquet_dir} (or its data/ folder)")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_rows(shards: Sequence[Path], with_masks: bool = False) -> Iterator[dict[str, Any]]:
    """Rows in global order: ID, index, modality, split, released target (and mask PNG bytes)."""
    import pyarrow.parquet as pq

    cols = ["reward_model", "extra_info"] + (["masks"] if with_masks else [])
    for shard in shards:
        pf = pq.ParquetFile(shard)
        row_in_shard = 0
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=cols)
            rewards = t.column("reward_model").to_pylist()
            extras = t.column("extra_info").to_pylist()
            masks = t.column("masks").to_pylist() if with_masks else [None] * len(extras)
            for r, e, m in zip(rewards, extras, masks):
                yield {"parquet_file": shard.name, "parquet_row": row_in_shard, "item_id": e["id"],
                       "index": int(e["index"]), "modality": e["modal"], "split": e["split"],
                       "ground_truth": r["ground_truth"],
                       "mask_png": (m[0]["bytes"] if m else None) if with_masks else None}
                row_in_shard += 1


def write_corrected_parquet(shards: Sequence[Path], out_dir: Path, new_gt: dict[tuple[str, int], str]) -> None:
    """Copy each shard to ``out_dir`` with ``reward_model.ground_truth`` replaced where ``new_gt`` says."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    for shard in shards:
        dest = out_dir / shard.name
        if dest.resolve() == shard.resolve():
            raise ValueError(f"refusing to overwrite the input shard {shard}")
        pf = pq.ParquetFile(shard)
        schema = pf.schema_arrow
        idx = schema.get_field_index("reward_model")
        row_in_shard = 0
        with pq.ParquetWriter(dest, schema, compression="snappy") as writer:
            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg)
                rm = t.column("reward_model").combine_chunks()
                if rm.null_count:
                    raise ValueError(f"{shard.name}: null reward_model rows are not supported")
                gt = rm.field("ground_truth").to_pylist()
                for i in range(len(gt)):
                    gt[i] = new_gt.get((shard.name, row_in_shard + i), gt[i])
                row_in_shard += len(gt)
                new_rm = pa.StructArray.from_arrays(
                    [pa.array(gt, type=rm.type.field("ground_truth").type), rm.field("style")],
                    fields=[rm.type.field(j) for j in range(rm.type.num_fields)])
                t = t.set_column(idx, schema.field(idx), new_rm)
                writer.write_table(t, row_group_size=len(t))


# --------------------------------------------------------------------------- main
def _fmt_factor(f: Optional[float]) -> str:
    return "1.0" if f is None else repr(f)


def run(parquet_dir: Path, split: str, out_csv: Path, verify_masks: bool, write_parquet: Optional[Path],
        check_sha: bool, force: bool = False) -> int:
    shards = find_shards(parquet_dir, split)
    failures = 0
    print(f"U-MRG-14K target correction ({DATASET}, expected revision {REVISION}), split '{split}'")
    for s in shards:
        if not check_sha:
            print(f"  {s.name}  (sha256 not checked)")
            continue
        digest, want = sha256(s), EXPECTED_SHA256.get(s.name)
        status = "OK" if digest == want else ("WARN unknown shard" if want is None else "WARN sha256 differs from the pinned revision")
        print(f"  [{status}] {s.name}  sha256={digest}")

    rows_out: list[dict[str, Any]] = []
    new_gt: dict[tuple[str, int], str] = {}
    by_rule: collections.Counter = collections.Counter()
    oob_before = oob_after_mis = oob_unflagged = layout_mismatch = 0
    mask_stats: collections.Counter = collections.Counter()
    mask_fail: list[str] = []
    census_disagree: list[str] = []
    min_iou_mis, ious_mis = 1.0, []
    for n, row in enumerate(iter_rows(shards, with_masks=verify_masks)):
        if row["index"] != n:
            print(f"[FAIL] row {n}: extra_info.index = {row['index']} (expected the global row number {n})")
            failures += 1
        if row["split"] != split:
            print(f"[FAIL] row {n}: extra_info.split = {row['split']!r} (expected {split!r})")
            failures += 1
        released = json.loads(row["ground_truth"])
        t = correct_target(row["item_id"], released)
        rb, rp, cb, cp = t["released_box"], t["released_points"], t["corrected_box"], t["corrected_points"]
        if ground_truth_json(rb, rp) != row["ground_truth"]:
            layout_mismatch += 1
        oob_r = out_of_bounds(rb, rp)
        oob_c = out_of_bounds(cb, cp) or min(cb + [v for p in cp for v in p]) < 0
        oob_before += oob_r
        if t["mis_scaled"]:
            by_rule[(t["rule"], tuple(t["source_wh"]))] += 1
            new_gt[(row["parquet_file"], row["parquet_row"])] = ground_truth_json(cb, cp)
            # a corrected target must lie on the 840 x 840 pixel grid (0..839)
            off_grid = out_of_bounds(cb, cp, IMAGE_SIZE - 1) or min(cb + [v for p in cp for v in p]) < 0
            oob_after_mis += off_grid
            if off_grid:
                print(f"[FAIL] row {n} {row['item_id']}: corrected target {cb} {cp} is outside the "
                      f"{IMAGE_SIZE} x {IMAGE_SIZE} pixel grid")
                failures += 1
        elif oob_r:
            oob_unflagged += 1
        wh = t["source_wh"]
        rec: dict[str, Any] = {
            "row_idx": n, "item_id": row["item_id"], "parquet_file": row["parquet_file"],
            "parquet_row": row["parquet_row"], "modality": row["modality"], "mis_scaled": int(t["mis_scaled"]),
            "rule": t["rule"], "source_w": wh[0] if wh else "", "source_h": wh[1] if wh else "",
            "sx": _fmt_factor(t["factor"][0] if t["factor"] else None),
            "sy": _fmt_factor(t["factor"][1] if t["factor"] else None),
        }
        rec.update(zip(TARGET_COLUMNS, [*rb, *rp[0], *rp[1], *cb, *cp[0], *cp[1]]))
        rec["released_out_of_bounds"] = int(oob_r)
        rec["corrected_out_of_bounds"] = int(oob_c)
        if verify_masks:
            mask = decode_mask(row["mask_png"])
            mc = mask_check(t, mask)
            mb = mc["mask_box"] or ["", "", "", ""]
            rec.update({"mask_x1": mb[0], "mask_y1": mb[1], "mask_x2": mb[2], "mask_y2": mb[3],
                        "released_box_iou_mask": f"{mc['released_iou']:.4f}",
                        "corrected_box_iou_mask": f"{mc['corrected_iou']:.4f}",
                        "corrected_corner_err_px": mc["corner_err"],
                        "corrected_p1_on_mask": int(mc["points_on"][0]), "corrected_p2_on_mask": int(mc["points_on"][1]),
                        "mask_check_pass": int(mc["pass"])})
            mask_stats["rows"] += 1
            mask_stats["pass"] += mc["pass"]
            mask_stats["points_on"] += sum(mc["points_on"])
            if t["mis_scaled"]:
                ious_mis.append(mc["corrected_iou"])
                min_iou_mis = min(min_iou_mis, mc["corrected_iou"])
            if not mc["pass"]:
                mask_fail.append(f"  row {n} {row['item_id']}: mis_scaled={t['mis_scaled']} corrected box {cb} "
                                 f"mask box {mc['mask_box']} IoU {mc['corrected_iou']:.3f} points on mask {mc['points_on']}")
            census = mc["released_corner_err"] > CORNER_TOL_PX
            if census != t["mis_scaled"]:
                census_disagree.append(f"  row {n} {row['item_id']}: ID rule mis_scaled={t['mis_scaled']}, released box "
                                       f"{rb} vs mask box {mc['mask_box']} (max corner error {mc['released_corner_err']} px)")
        rows_out.append(rec)

    n_rows, n_mis = len(rows_out), sum(r["mis_scaled"] for r in rows_out)
    n_mis_oob = sum(r["mis_scaled"] and r["released_out_of_bounds"] for r in rows_out)
    if n_mis and not n_mis_oob and not force:
        # On the release, most flagged rows lie outside the frame (test 573/647, train 2,768/3,135).
        # None doing so means the targets were already divided once; dividing again would corrupt them.
        print(f"[FAIL] none of the {n_mis} rows the rule flags has a coordinate > {OOB_LIMIT}: this copy looks "
              "already corrected. Apply the rule once, to the released targets (override with --force).")
        return 1
    print(f"Rows: {n_rows}; mis-scaled by the ID rule: {n_mis} ({100 * n_mis / max(n_rows, 1):.1f}%), "
          f"of which {n_mis_oob} have a released coordinate > {OOB_LIMIT}")
    exp = EXPECTED_COUNTS.get(split)
    if exp is not None:
        ok = (n_rows, n_mis) == exp
        print(f"  [{'OK' if ok else 'WARN'}] expected at revision {REVISION[:8]}: {exp[0]} rows, {exp[1]} mis-scaled")
    print("  rule / source W x H / factor -> rows:")
    for (rule, (w, h)), c in sorted(by_rule.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"    {rule:<18} {w}x{h:<5} {1024 / w:.4f} x {1024 / h:.4f}  {c}")
    print(f"  rows with a released coordinate > {OOB_LIMIT}: {oob_before}; of these not flagged by the rule: {oob_unflagged}")
    print(f"  mis-scaled rows still outside the frame after correction: {oob_after_mis}")
    if layout_mismatch:
        print(f"  note: {layout_mismatch} released ground_truth strings differ in layout from json.dumps "
              "(the corrected parquet keeps unchanged rows verbatim)")
    if oob_unflagged:
        print(f"[WARN] {oob_unflagged} out-of-bounds rows match no size rule: this copy differs from the audited revision")
    if verify_masks:
        print(f"Mask checks: {mask_stats['pass']}/{mask_stats['rows']} rows pass (box IoU >= {BOX_IOU_MIN} or every corner "
              f"within {CORNER_TOL_PX} px, and both points on the mask); points on mask {mask_stats['points_on']}/{2 * mask_stats['rows']}")
        if ious_mis:
            ious_mis.sort()
            print(f"  mis-scaled rows, corrected box IoU vs mask tight box: min {min_iou_mis:.3f}, "
                  f"median {ious_mis[len(ious_mis) // 2]:.3f}")
        print(f"  ID rule vs mask census (released box corner > {CORNER_TOL_PX} px from the mask box): "
              f"{len(census_disagree)} disagreements")
        for line in census_disagree[:50]:
            print(line)
        for line in mask_fail[:50]:
            print(line)
        failures += len(mask_fail)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = CSV_COLUMNS + (MASK_COLUMNS if verify_masks else [])
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows_out)
    print(f"Wrote {out_csv} ({n_rows} rows)")
    if write_parquet is not None:
        write_corrected_parquet(shards, write_parquet, new_gt)
        print(f"Wrote corrected shards to {write_parquet} ({len(new_gt)} rows changed). They contain the dataset's "
              "images and masks: keep them local.")
    print(f"checks failed: {failures}")
    return 1 if failures else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parquet-dir", type=Path, required=True,
                    help="folder with the downloaded <split>-*-of-*.parquet shards (or its parent holding data/)")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--out", type=Path, required=True, help="output CSV of released and corrected targets")
    ap.add_argument("--verify-masks", action="store_true", help="check every corrected target against its GT mask")
    ap.add_argument("--write-parquet", type=Path, default=None,
                    help="also write corrected copies of the shards to this folder (local use only)")
    ap.add_argument("--skip-sha256", action="store_true", help="do not hash the shards against the pinned revision")
    ap.add_argument("--force", action="store_true",
                    help="run even if the copy looks already corrected (no flagged row out of bounds)")
    args = ap.parse_args(argv)
    if args.write_parquet is not None and args.write_parquet.resolve() in {
            p.parent.resolve() for p in find_shards(args.parquet_dir, args.split)}:
        ap.error("--write-parquet must be a different folder from the input shards")
    return run(args.parquet_dir, args.split, args.out, args.verify_masks, args.write_parquet, not args.skip_sha256,
               args.force)


if __name__ == "__main__":
    sys.exit(main())
