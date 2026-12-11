#!/usr/bin/env python3
"""
Reproduce the U-MRG-14K ground-truth box/point scaling problem (zzzyzh/U_MRG_14k, test split).

What it checks
  0. Which dataset revision the public viewer serves (the audit used c09466bec193fc4600d1cfacde3e15918ba7e2a4).
  1. All 2,480 test rows: how many GT `bbox_2d` / `point_2d` coordinates lie outside the 840x840 image.
  2. A random sample of test rows (default 300, seed 0): the GT box is compared with the tight
     bounding box of the released GT mask. Per-axis scale factors (through the origin) are fitted,
     and for IDs that carry an IMIS-style shape tuple ".(K, H, W, 1)" the fitted factors are compared
     with the rule  released = correct * (1024 / W, 1024 / H).
  3. Shape-tuple IDs: fitted factors vs (1024/W, 1024/H).
  4. The exact rule from the IDs on all rows and on the sample: which rows it flags, and whether
     dividing by (1024/W, 1024/H) brings box and points back onto the mask.
     W x H: IMIS shape tuple ".(K, H, W, 1)" (W = H = 1024 means factor 1); EndoVis "seq_*" 512x512;
     PH2 "IMD*" 768x560; SICAPv2 tiles "<nn>B<digits>[letter]_Block_Region_*" 512x512.

Data access: only the public Hugging Face dataset-viewer API and the dataset info API (no dataset
download, no login). Requirements: Python >= 3.8, numpy, Pillow.
Usage:  python3 repro_umrg_scaling.py [--n 300] [--seed 0]
        (a few minutes: fetching the 25 metadata pages takes about 2.5 minutes, then one mask per sampled row)

Notes
  - The viewer serves masks as JPEG; they are thresholded at 128. The raw parquet masks are binary
    {0,255} PNGs; on the raw parquet, every GT box is either within 2 px of the mask box or off by a
    pure per-axis scale, with nothing in between (full census: 647/2,480 off, 1,833 within 2 px).
  - The viewer's signed asset URLs expire; the script always fetches fresh row pages.
"""
import argparse, io, json, math, random, re, sys, time, urllib.request, urllib.error
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

API = "https://datasets-server.huggingface.co/rows?dataset=zzzyzh%2FU_MRG_14k&config=default&split=test"
INFO = "https://huggingface.co/api/datasets/zzzyzh/U_MRG_14k"
AUDITED_REVISION = "c09466bec193fc4600d1cfacde3e15918ba7e2a4"
N_TEST, PAGE, SIZE = 2480, 100, 840

IMIS_TUPLE = re.compile(r"\.\((\d+), (\d+), (\d+), (\d+)\)")
FAMILY_WH = ((re.compile(r"^seq_\d+_frame\d+"), (512, 512)),            # EndoVis
             (re.compile(r"^IMD\d+_"), (768, 560)),                     # PH2
             (re.compile(r"^\d\dB\d+[A-Z]?_Block_Region_"), (512, 512)))  # SICAPv2 tile


def get(url, as_json=True):
    delay = 5
    for _ in range(10):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            return json.loads(data) if as_json else data
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(delay); delay = min(2 * delay, 120)
    raise RuntimeError("giving up on " + url)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def rule_factor(item_id):
    """(1024/W, 1024/H) from the ID, or None when no size rule applies or the source is 1024x1024."""
    m = IMIS_TUPLE.search(item_id)
    wh = (int(m.group(3)), int(m.group(2))) if m else next((wh for pat, wh in FAMILY_WH if pat.match(item_id)), None)
    if wh is None or wh == (1024, 1024):
        return None
    return 1024.0 / wh[0], 1024.0 / wh[1]


def undo(v, s):
    return int(math.floor(v / s + 0.5))  # round half up, as on the 840 px grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="number of test rows whose masks are checked")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # ---- 0. revision ----
    try:
        sha = get(INFO).get("sha")
        print(f"[0] Dataset revision served: {sha} ({'the audited revision' if sha == AUDITED_REVISION else 'differs from the audited ' + AUDITED_REVISION})")
    except Exception as e:  # informational only
        print(f"[0] Could not read the dataset revision ({e}); the audit used {AUDITED_REVISION}.")

    # ---- 1. all test rows: metadata only ----
    rows = []
    for off in range(0, N_TEST, PAGE):
        d = get(f"{API}&offset={off}&length={PAGE}")
        for r in d["rows"]:
            row = r["row"]; gt = json.loads(row["reward_model"]["ground_truth"])
            rows.append({"idx": r["row_idx"], "id": row["extra_info"]["id"], "modal": row["extra_info"]["modal"],
                         "box": gt["bbox_2d"], "pts": gt["point_2d"],
                         "wh": (row["images"][0]["width"], row["images"][0]["height"]), "page": off})
        time.sleep(0.3)
    assert len(rows) == N_TEST, len(rows)
    assert all(r["wh"] == (SIZE, SIZE) for r in rows), "expected every image to be 840x840"

    def oob(r):
        return any(c > SIZE for c in r["box"]) or any(c > SIZE for p in r["pts"] for c in p)

    tot, bad = Counter(), Counter()
    for r in rows:
        tot[r["modal"]] += 1; bad[r["modal"]] += oob(r)
        r["rule"] = rule_factor(r["id"])
    print(f"[1] Test rows: {len(rows)}; all images and masks are {SIZE}x{SIZE}.")
    print(f"    Rows with any GT box/point coordinate > {SIZE}: {sum(bad.values())} "
          f"({100 * sum(bad.values()) / len(rows):.1f}%)")
    for m, n in tot.most_common():
        print(f"      {m:<22}{bad[m]:>4} / {n:<4} ({100 * bad[m] / n:5.1f}%)")

    # ---- 2. sample: GT box vs tight box of the GT mask ----
    rng = random.Random(args.seed)
    sample = sorted(rng.sample(range(len(rows)), args.n))
    want = defaultdict(list)
    for i in sample:
        want[rows[i]["page"]].append(i)
    results = []
    for off, idxs in sorted(want.items()):
        d = get(f"{API}&offset={off}&length={PAGE}")  # fresh signed mask URLs
        by_idx = {r["row_idx"]: r["row"] for r in d["rows"]}
        for i in idxs:
            r = rows[i]
            m = np.array(Image.open(io.BytesIO(get(by_idx[r["idx"]]["masks"][0]["src"], as_json=False))).convert("L")) > 127
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            mb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]  # inclusive, like the GT boxes
            g = r["box"]
            sx = (g[0] * mb[0] + g[2] * mb[2]) / (mb[0] ** 2 + mb[2] ** 2)
            sy = (g[1] * mb[1] + g[3] * mb[3]) / (mb[1] ** 2 + mb[3] ** 2)
            fixed = [g[0] / sx, g[1] / sy, g[2] / sx, g[3] / sy]
            pts_on = sum(1 for (px, py) in r["pts"] if 0 <= int(py) < SIZE and 0 <= int(px) < SIZE and m[int(py), int(px)])
            pts_on_fixed = sum(1 for (px, py) in r["pts"]
                               if 0 <= round(py / sy) < SIZE and 0 <= round(px / sx) < SIZE and m[round(py / sy), round(px / sx)])
            f = r["rule"] or (1.0, 1.0)  # exact rule (section 4)
            rule_box = [undo(g[0], f[0]), undo(g[1], f[1]), undo(g[2], f[0]), undo(g[3], f[1])]
            rule_pts = [(undo(px, f[0]), undo(py, f[1])) for px, py in r["pts"]]
            pts_on_rule = sum(1 for (px, py) in rule_pts if 0 <= py < SIZE and 0 <= px < SIZE and m[py, px])
            shape = re.search(r"\.\((\d+), (\d+), (\d+), (\d+)\)", r["id"])
            results.append({**r, "mask_box": mb, "iou": iou(g, mb), "sx": sx, "sy": sy,
                            "iou_fixed": iou(fixed, mb), "pts_on": pts_on, "pts_on_fixed": pts_on_fixed,
                            "iou_rule": iou(rule_box, mb), "pts_on_rule": pts_on_rule,
                            "HW": (int(shape.group(2)), int(shape.group(3))) if shape else None})
        time.sleep(0.3)

    wrong = [x for x in results if x["iou"] < 0.6]
    ok = [x for x in results if x["iou"] >= 0.6]
    lo, hi = wilson(len(wrong), len(results))
    print(f"\n[2] Random sample (seed {args.seed}): {len(results)} test rows, GT box vs tight box of the GT mask.")
    print(f"    IoU >= 0.6 (consistent): {len(ok)}  | min IoU in this group: {min((x['iou'] for x in ok), default=float('nan')):.3f}")
    print(f"    IoU <  0.6 (wrong):      {len(wrong)}  | max IoU in this group: {max((x['iou'] for x in wrong), default=float('nan')):.3f}")
    print(f"    Estimated share of wrong test targets: {100 * len(wrong) / len(results):.1f}% "
          f"(95% Wilson CI {100 * lo:.1f}-{100 * hi:.1f}%), of which in-bounds: {sum(not oob(x) for x in wrong)}")
    print(f"    Out-of-bounds rows in sample that are wrong: {sum(oob(x) for x in wrong)} / {sum(oob(x) for x in results)}")
    print(f"    Wrong rows fixed to IoU >= 0.9 by a per-axis rescale: {sum(x['iou_fixed'] >= 0.9 for x in wrong)} / {len(wrong)}")
    print(f"    GT points lying on the mask, wrong rows: raw {sum(x['pts_on'] for x in wrong)} / {2 * len(wrong)}, "
          f"after rescale {sum(x['pts_on_fixed'] for x in wrong)} / {2 * len(wrong)}")
    print(f"    GT points lying on the mask, consistent rows: {sum(x['pts_on'] for x in ok)} / {2 * len(ok)}")
    by_mod = Counter(x["modal"] for x in results); bad_mod = Counter(x["modal"] for x in wrong)
    for m, n in by_mod.most_common():
        print(f"      {m:<22}{bad_mod[m]:>4} / {n:<4} wrong")

    rule = [x for x in wrong if x["HW"]]
    agree = [x for x in rule if abs(x["sx"] * x["HW"][1] / 1024 - 1) < 0.03 and abs(x["sy"] * x["HW"][0] / 1024 - 1) < 0.03]
    print(f"\n[3] Wrong rows whose ID carries a shape tuple (K, H, W, 1): {len(rule)}; fitted (sx, sy) == (1024/W, 1024/H) "
          f"within 3%: {len(agree)}")
    print(f"    Consistent rows with a shape tuple: {sum(1 for x in ok if x['HW'])}; their (W, H): "
          f"{dict(Counter((x['HW'][1], x['HW'][0]) for x in ok if x['HW']))}")
    print("    Most common fitted (sx, sy) among wrong rows:",
          Counter((round(x['sx'], 2), round(x['sy'], 2)) for x in wrong).most_common(8))
    print("\n    Examples (id | GT box | mask tight box | fitted sx, sy):")
    for x in sorted(wrong, key=lambda x: x["id"])[:8]:
        print(f"      {x['id'][:70]:<70} | {x['box']} | {x['mask_box']} | {x['sx']:.2f}, {x['sy']:.2f}")

    # ---- 4. the exact rule from the IDs ----
    flagged = [r for r in rows if r["rule"]]
    print(f"\n[4] Exact rule released = correct * (1024/W, 1024/H), W x H from the ID.")
    print(f"    All rows: flagged by the rule {len(flagged)} / {len(rows)} ({100 * len(flagged) / len(rows):.1f}%); "
          f"out-of-bounds rows flagged {sum(oob(r) for r in flagged)} / {sum(oob(r) for r in rows)}")
    w_fl = [x for x in wrong if x["rule"]]; ok_fl = [x for x in ok if x["rule"]]
    print(f"    Sample: wrong rows flagged {len(w_fl)} / {len(wrong)}; consistent rows flagged {len(ok_fl)} / {len(ok)}")
    if wrong:
        print(f"    Wrong rows after dividing by the rule factor: box IoU >= 0.9 for "
              f"{sum(x['iou_rule'] >= 0.9 for x in wrong)} / {len(wrong)} (min {min(x['iou_rule'] for x in wrong):.3f}); "
              f"points on the mask {sum(x['pts_on_rule'] for x in wrong)} / {2 * len(wrong)}")
    ex = next((r for r in rows if r["id"] == "IMD389_lesion_000.png"), None)
    if ex:
        f = ex["rule"]
        print(f"    Issue #4 example IMD389_lesion_000.png: factor {f[0]:.4f} x {f[1]:.4f}; box {ex['box']} -> "
              f"{[undo(ex['box'][0], f[0]), undo(ex['box'][1], f[1]), undo(ex['box'][2], f[0]), undo(ex['box'][3], f[1])]}; "
              f"points {ex['pts']} -> {[[undo(px, f[0]), undo(py, f[1])] for px, py in ex['pts']]}")


if __name__ == "__main__":
    main()
