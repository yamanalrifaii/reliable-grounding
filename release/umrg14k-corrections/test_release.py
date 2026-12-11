"""Checks for the U-MRG-14K corrections release. Standard library only.

Run either way (from anywhere)::

    python3 -I test_release.py            # plain runner, exit status 1 on any failure
    python3 -m pytest test_release.py     # pytest also collects the test_* functions

What is checked:

- ``SHA256SUMS`` matches every file it lists;
- ``corrected_targets.csv``: 2,480 rows, header, unique IDs in ``row_idx`` order, 647 mis-scaled
  rows by rule, and for every row the rule itself: ``corrected = round_half_up(released / s)`` per
  axis and ``released = corrected x s`` up to that rounding (``|corrected * s - released| <= s / 2``),
  with ``s = 1024 / W`` (``1024 / H`` for y) from the item ID; unchanged rows have ``s = 1`` and
  ``corrected == released``; every row passes the mask check;
- ``leakage_and_subsets.csv``: same items and order, 0/1 flags, every clean subset equal to its
  definition from the exposure flags, and the subset sizes in README.md;
- no question text, image or mask data in either CSV (column names, cell lengths, PNG/base64
  signatures, question marks; and, when the project's ``benchmark/items.jsonl`` is found next to
  this folder, that no question string occurs anywhere in either file).
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGETS = HERE / "corrected_targets.csv"
LEAKAGE = HERE / "leakage_and_subsets.csv"
SUMS = HERE / "SHA256SUMS"
ITEMS_JSONL = HERE.parents[1] / "benchmark" / "items.jsonl"  # present in the project, not needed by users

N_ITEMS = 2480
N_MIS_SCALED = 647
MIS_BY_RULE = {"imis_shape_tuple": 516, "endovis_seq": 110, "ph2_imd": 20, "sicapv2_tile": 1}
UNCHANGED_BY_RULE = {"imis_shape_tuple_1024": 68, "none": 1765}
# (items, volume groups); rule V unless the column ends in _audit (README "Exact counts")
SUBSET_SIZES = {
    "MedReasoner_trainvol_removed": (1721, 729),
    "clean_MedReasoner": (1425, 601),
    "clean_MedPLIB": (1549, 674),
    "clean_BiomedParse": (2278, 861),
    "clean_UniBiomed": (2054, 794),
    "clean_shared_strict": (769, 344),
    "clean_MedReasoner_novideo": (1362, 544),
    "clean_shared_strict_novideo": (746, 322),
    "clean_MedReasoner_audit": (1447, 623),
    "clean_MedPLIB_audit": (1554, 679),
    "clean_shared_strict_audit": (774, 349),
}
FLAG_SIZES = {  # items (rule V unless _audit)
    "umrg_train_same_volume": 759, "umrg_train_same_volume_audit": 737,
    "mecovqa_same_volume": 931, "mecovqa_same_volume_audit": 926,
    "mecovqa_exact_image": 128, "mecovqa_grounding_volume": 538, "lingshu_source_dataset": 296,
    "unibiomed_dataset_exposed": 260, "biomedparse_split_unverified": 202,
}
NO_VIDEO_KEY_SOURCES = ("Kvasir-SEG", "NeoPolyp", "PolypGen")
FORBIDDEN_COLUMNS = {"query", "prompt", "prompt_medreasoner", "problem", "answer", "question", "images", "masks"}

TARGET_HEADER = [
    "item_id", "row_idx", "parquet_file", "parquet_row", "modality", "group6", "source_family",
    "source_dataset", "volume_group", "mis_scaled", "rule", "source_w", "source_h", "sx", "sy",
    "released_x1", "released_y1", "released_x2", "released_y2",
    "released_p1_x", "released_p1_y", "released_p2_x", "released_p2_y",
    "corrected_x1", "corrected_y1", "corrected_x2", "corrected_y2",
    "corrected_p1_x", "corrected_p1_y", "corrected_p2_x", "corrected_p2_y",
    "released_out_of_bounds", "mask_x1", "mask_y1", "mask_x2", "mask_y2",
    "released_box_iou_mask", "corrected_box_iou_mask", "corrected_corner_err_px",
    "released_points_on_mask", "corrected_p1_on_mask", "corrected_p2_on_mask", "mask_check_pass",
]
LEAKAGE_HEADER = [
    "item_id", "row_idx", "modality", "group6", "source_family", "source_dataset", "volume_group",
    "volume_group_audit", "rule_v_override", "mis_scaled",
    "umrg_train_same_volume", "mecovqa_same_volume", "mecovqa_exact_image", "mecovqa_grounding_volume",
    "lingshu_source_dataset", "unibiomed_dataset_exposed", "biomedparse_split_unverified",
    "umrg_train_same_volume_audit", "mecovqa_same_volume_audit",
    "MedReasoner_trainvol_removed", "clean_MedReasoner", "clean_MedPLIB", "clean_BiomedParse", "clean_UniBiomed",
    "clean_shared_strict", "clean_MedReasoner_novideo", "clean_shared_strict_novideo",
    "clean_MedReasoner_audit", "clean_MedPLIB_audit", "clean_shared_strict_audit",
]
XS = ["released_x1", "released_x2", "released_p1_x", "released_p2_x"]
YS = ["released_y1", "released_y2", "released_p1_y", "released_p2_y"]


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as fh:
        r = csv.DictReader(fh)
        return list(r.fieldnames or []), list(r)


def _rule_module():
    spec = importlib.util.spec_from_file_location("umrg_correct_train_targets", HERE / "correct_train_targets.py")
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(mod)
    return mod


def _round_half_up(v: float) -> int:
    return int(math.floor(v + 0.5))


def _groups(rows: list[dict[str, str]], col: str) -> tuple[int, int]:
    sel = [r for r in rows if r[col] == "1"]
    return len(sel), len({r["volume_group"] for r in sel})


# --------------------------------------------------------------------------- tests
def test_sha256sums() -> None:
    lines = [ln for ln in SUMS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 6, f"SHA256SUMS lists only {len(lines)} files"
    for ln in lines:
        digest, name = ln.split("  ", 1)
        got = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        assert got == digest, f"{name}: sha256 {got} != SHA256SUMS {digest} (rerun build.py --sums-only after edits)"


def test_targets_shape_and_ids() -> None:
    header, rows = _read(TARGETS)
    assert header == TARGET_HEADER, f"unexpected header {header}"
    assert len(rows) == N_ITEMS, len(rows)
    assert [int(r["row_idx"]) for r in rows] == list(range(N_ITEMS)), "rows not in row_idx order 0..2479"
    assert len({r["item_id"] for r in rows}) == N_ITEMS, "duplicate item_id"


def test_rule_reproduces_released() -> None:
    _, rows = _read(TARGETS)
    rule_mod = _rule_module()
    mis = Counter(r["rule"] for r in rows if r["mis_scaled"] == "1")
    unchanged = Counter(r["rule"] for r in rows if r["mis_scaled"] == "0")
    assert sum(mis.values()) == N_MIS_SCALED and dict(mis) == MIS_BY_RULE, dict(mis)
    assert dict(unchanged) == UNCHANGED_BY_RULE, dict(unchanged)
    for r in rows:
        rule, wh = rule_mod.source_size(r["item_id"])
        assert rule == r["rule"], f"{r['item_id']}: rule {r['rule']} but the ID gives {rule}"
        sx, sy = float(r["sx"]), float(r["sy"])
        if r["mis_scaled"] == "1":
            w, h = int(r["source_w"]), int(r["source_h"])
            assert (w, h) == tuple(wh) and (w, h) != (1024, 1024)
            assert sx == 1024 / w and sy == 1024 / h, f"{r['item_id']}: factor ({sx}, {sy}) != (1024/{w}, 1024/{h})"
        else:
            assert sx == sy == 1.0, f"{r['item_id']}: unchanged row with factor ({sx}, {sy})"
        for cols, s in ((XS, sx), (YS, sy)):
            for c in cols:
                cc = c.replace("released", "corrected")
                released, corrected = int(r[c]), int(r[cc])
                assert corrected == _round_half_up(released / s), \
                    f"{r['item_id']} {cc}: {corrected} != round_half_up({c} {released} / {s})"
                assert abs(corrected * s - released) <= s / 2 + 1e-9, \
                    f"{r['item_id']} {c}: {released} != {cc} {corrected} x {s} up to rounding"
                assert 0 <= corrected <= 839, f"{r['item_id']} {cc}: {corrected} outside the 840 px grid"
    assert sum(r["released_out_of_bounds"] == "1" for r in rows) == 573
    assert all(r["mis_scaled"] == "1" for r in rows if r["released_out_of_bounds"] == "1")


def test_mask_checks() -> None:
    _, rows = _read(TARGETS)
    assert all(r["mask_check_pass"] == "1" for r in rows), "an item fails the mask check"
    assert all(r["corrected_p1_on_mask"] == r["corrected_p2_on_mask"] == "1" for r in rows)
    mis = [r for r in rows if r["mis_scaled"] == "1"]
    ious = sorted(float(r["corrected_box_iou_mask"]) for r in mis)
    assert ious[0] >= 0.9 and round(ious[0], 3) == 0.926, ious[0]
    assert max(int(r["corrected_corner_err_px"]) for r in mis) <= 1
    assert sum(int(r["released_points_on_mask"]) for r in mis) == 2  # before correction
    assert max(float(r["released_box_iou_mask"]) for r in mis) < 0.34


def test_leakage_and_subsets() -> None:
    header, rows = _read(LEAKAGE)
    _, targets = _read(TARGETS)
    assert header == LEAKAGE_HEADER, f"unexpected header {header}"
    assert [r["item_id"] for r in rows] == [t["item_id"] for t in targets], "item order differs from corrected_targets.csv"
    assert all(r["mis_scaled"] == t["mis_scaled"] and r["volume_group"] == t["volume_group"]
               for r, t in zip(rows, targets))
    binary = [c for c in header if c not in ("item_id", "row_idx", "modality", "group6", "source_family",
                                             "source_dataset", "volume_group", "volume_group_audit", "rule_v_override")]
    assert all(r[c] in ("0", "1") for r in rows for c in binary), "non-0/1 flag"
    b = lambda r, c: r[c] == "1"  # noqa: E731
    for r in rows:
        for sfx, umrg, meco in (("", "umrg_train_same_volume", "mecovqa_same_volume"),
                                ("_audit", "umrg_train_same_volume_audit", "mecovqa_same_volume_audit")):
            mr = not b(r, umrg) and not b(r, "lingshu_source_dataset")
            mp = not b(r, meco)
            ub = not b(r, "biomedparse_split_unverified") and not b(r, "unibiomed_dataset_exposed")
            assert b(r, f"clean_MedReasoner{sfx}") == mr and b(r, f"clean_MedPLIB{sfx}") == mp, r["item_id"]
            assert b(r, f"clean_shared_strict{sfx}") == (mr and mp and ub), r["item_id"]
        assert b(r, "clean_BiomedParse") == (not b(r, "biomedparse_split_unverified"))
        assert b(r, "clean_UniBiomed") == (b(r, "clean_BiomedParse") and not b(r, "unibiomed_dataset_exposed"))
        assert b(r, "MedReasoner_trainvol_removed") == (not b(r, "umrg_train_same_volume"))
        novideo = r["source_dataset"] in NO_VIDEO_KEY_SOURCES
        assert b(r, "clean_MedReasoner_novideo") == (b(r, "clean_MedReasoner") and not novideo)
        assert b(r, "clean_shared_strict_novideo") == (b(r, "clean_shared_strict") and not novideo)
        if not r["rule_v_override"]:
            assert r["volume_group"] == r["volume_group_audit"]
            assert r["umrg_train_same_volume"] == r["umrg_train_same_volume_audit"]
            assert r["mecovqa_same_volume"] == r["mecovqa_same_volume_audit"]
    assert sum(bool(r["rule_v_override"]) for r in rows) == 27
    for col, want in FLAG_SIZES.items():
        assert sum(b(r, col) for r in rows) == want, f"{col}: {sum(b(r, col) for r in rows)} != {want}"
    for col, want in SUBSET_SIZES.items():
        got = _groups(rows if not col.endswith("_audit") else
                      [{**r, "volume_group": r["volume_group_audit"]} for r in rows], col)
        assert got == want, f"{col}: {got} != {want} (items, volume groups)"
    assert len({r["volume_group"] for r in rows}) == 968 and len({r["volume_group_audit"] for r in rows}) == 987


def test_no_question_text_images_or_masks() -> None:
    for path in (TARGETS, LEAKAGE):
        header, rows = _read(path)
        assert not FORBIDDEN_COLUMNS & {h.lower() for h in header}, f"{path.name}: forbidden column"
        text = path.read_text(encoding="utf-8")
        for sig in ("iVBORw0KGgo", "\\x89PNG", "/9j/", "data:image"):
            assert sig not in text, f"{path.name}: looks like embedded image data ({sig!r})"
        for r in rows:
            for c, v in r.items():
                assert len(v) < 200, f"{path.name} {c}: {len(v)}-character cell"
                assert not v.rstrip().endswith("?"), f"{path.name} {c}: cell ends with '?': {v!r}"
        if ITEMS_JSONL.is_file():
            with ITEMS_JSONL.open(encoding="utf-8") as fh:
                questions = {s for line in fh if line.strip()
                             for s in (json.loads(line)["query"], json.loads(line)["prompt_medreasoner"])}
            questions.discard(None)  # the public repository ships items.jsonl without questions until restored
            if questions:
                assert len(questions) > 100
                hits = [q for q in questions if q.strip() and q.strip() in text]
                assert not hits, f"{path.name}: contains question text, e.g. {hits[0][:60]!r}"


def main() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    if not ITEMS_JSONL.is_file():
        print(f"note: {ITEMS_JSONL} not found; the question-string scan was skipped (the other checks ran)")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
