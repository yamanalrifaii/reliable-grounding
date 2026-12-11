"""Map U-MRG-14K test categories to BiomedParse v1's target vocabulary, and report coverage.

BiomedParse v1 segments a fixed set of named targets learned from
BiomedParseData (microsoft/BiomedParse @ db5c10782dab2377db4f68bbc03f71c54572e51b,
README "Finetune": only targets seen in pre-training are segmented reliably).
Its text prompt is the target name; training sentences were
``f"{target} in {site} {modality}"`` (``biomedparse_datasets/create-customer-datasets.py``
L56-L68). Its presence p-value (``inference_utils/output_processing.py``
L8-L29 ``check_mask_stats``) exists only for ``(modality-site key, target)``
pairs listed in ``target_dist.json``.

How each item is mapped (:func:`resolve`):

* **exact** - the 1,531 BiomedParse-family items (``source_family ==
  "BiomedParse"``) keep BiomedParseData's mask file name
  ``<image>_<MODALITY>_<SITE>_<target>_<nnn>.png`` (spaces of the target were
  written as ``_``; BiomedParse forbids ``_`` inside targets). The target,
  site and modality are read back from the id (:func:`parse_biomedparse_id`),
  so the prompt is the exact name BiomedParse was trained on for that image
  (including its own spelling ``public symphysis``).
* **synonym** - other items whose category is a BiomedParse target in the
  same modality under another name (e.g. WORD ``kidney_left`` -> ``left
  kidney`` in abdomen CT). :data:`SYNONYMS` lists every such pair; each
  target must be evidenced for that modality/site by an exact-tier id or by
  ``target_dist.json`` (enforced by the tests).
* **none** - everything else (head-and-neck CT organs, CT cardiac chambers,
  colon/intestine/rectum/femur CT, surgical instruments, stroke/MS/PI-CAI/
  vestibular-schwannoma MRI, ICH and PET lesions, lung vessels, the
  breast-tumour US volumes whose BiomedParse names are benign/malignant
  only, the prostate-cancer pathology tile). These items are not run.

P-values: :func:`pvalue_target` picks the first ``(key, target)`` candidate
present in the ``target_dist.json`` actually loaded. The candidate keys follow
upstream's ``<Modality>-<Site>`` naming (``BIOMED_OBJECTS`` in
``utilities/constants.py`` L20-L33). One assumption: BiomedParseData's
``CT_liver`` images of the ``liver`` target (liver window) are scored with
``CT-Abdomen / "liver (non abdomen window)"``. The runtime file is the HF
copy (microsoft/BiomedParse @ e473e5b2, gated; it differs from the GitHub LFS
copy embedded below, 11,739 vs 11,183 bytes), so the p-value coverage in the
report is computed against the GitHub copy and recomputed at run time
(``meta.json["x_pvalue_coverage"]``).

``python -m inference.biomedparse_oracle.vocab --write`` regenerates
``category_map.csv`` and ``coverage.md`` next to this file from ``items.jsonl``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

BP_REPO = "microsoft/BiomedParse"
#: GitHub code (main, "v2 migration notice", 2025-07-15); v1 inference code is unchanged there.
BP_CODE_COMMIT = "db5c10782dab2377db4f68bbc03f71c54572e51b"
#: HF weights revision (biomedparse_v1.pt, target_dist.json, config.yaml), gated with auto-approval.
BP_HF_REVISION = "e473e5b2b1a3f44649734afd3dc7cf1770aaa9e2"
BP_V1_FILE = "biomedparse_v1.pt"
BP_V1_SHA256 = "66716517a59e5b8060dc87732a4d65fea1f699ecec3f6a8440749f3ea2b917dc"
#: git blob id of HF target_dist.json @ e473e5b2 (HF API ``blobId``; 11,739 bytes).
TARGET_DIST_HF_BLOB_SHA1 = "2b92767592ca6261c1ec3d10374d810978bc8406"
#: sha256 of the GitHub LFS copy inference_utils/target_dist.json @ db5c107 (11,183 bytes).
TARGET_DIST_GITHUB_SHA256 = "1ef667c043867efc28b0c217448f99c0a8f24f11ffceb02923eaf7e4c39038ed"

#: Keys and target names (not the beta parameters) of the GitHub LFS target_dist.json @ db5c107.
GITHUB_TARGET_DIST_TARGETS: Dict[str, Tuple[str, ...]] = {
    "CT-Abdomen": ("postcava", "aorta", "right kidney", "kidney", "left kidney", "duodenum", "pancreas",
                   "liver (non abdomen window)", "liver", "spleen", "stomach", "gallbladder", "left adrenal gland",
                   "adrenal gland", "right adrenal gland", "bladder", "esophagus"),
    "CT-Chest": ("nodule", "COVID-19 infection", "tumor"),
    "MRI-Abdomen": ("aorta", "postcava", "right kidney", "duodenum", "kidney", "left kidney", "liver", "pancreas",
                    "gallbladder", "stomach", "spleen", "left adrenal gland", "adrenal gland", "right adrenal gland",
                    "esophagus"),
    "MRI-Cardiac": ("left heart ventricle", "myocardium", "right heart ventricle"),
    "MRI-FLAIR-Brain": ("edema", "tumor core", "whole tumor"),
    "MRI-T1-Gd-Brain": ("enhancing tumor", "non-enhancing tumor", "tumor core"),
    "Pathology": ("connective tissue cells", "inflammatory cells", "neoplastic cells", "epithelial cells"),
    "X-Ray-Chest": ("left lung", "lung", "right lung"),
    "Ultrasound-Cardiac": ("left heart atrium", "left heart ventricle"),
    "Endoscopy": ("neoplastic polyp", "polyp", "non-neoplastic polyp"),
    "Fundus": ("optic cup", "optic disc"),
    "Dermoscopy": ("lesion", "melanoma"),
    "OCT": ("edema",),
}

#: BiomedParseData modality tokens as they appear in file names.
BP_MODALITIES: Tuple[str, ...] = ("CT", "MRI", "MRI-FLAIR", "MRI-T1-Gd", "MRI-ADC", "MRI-T2", "X-Ray", "ultrasound",
                                  "endoscope", "fundus", "pathology", "dermoscopy", "OCT", "mammography")
_MOD_ALT = "|".join(re.escape(m) for m in sorted(BP_MODALITIES, key=len, reverse=True))
_ID_RE = re.compile(rf"^(?P<image>.*)_(?P<mod>{_MOD_ALT})_(?P<site>[^_]*)_(?P<target>.+?)_(?P<idx>\d{{3}})\.png$")

#: (source_dataset, category) -> (BiomedParse modality token, site, target) for non-BiomedParse-family items.
SYNONYMS: Dict[Tuple[str, str], Tuple[str, str, str]] = {
    ("WORD", "bladder"): ("CT", "abdomen", "bladder"),
    ("WORD", "duodenum"): ("CT", "abdomen", "duodenum"),
    ("WORD", "kidney_left"): ("CT", "abdomen", "left kidney"),
    ("WORD", "kidney_right"): ("CT", "abdomen", "right kidney"),
    ("WORD", "liver"): ("CT", "abdomen", "liver"),
    ("WORD", "pancreas"): ("CT", "abdomen", "pancreas"),
    ("WORD", "spleen"): ("CT", "abdomen", "spleen"),
    ("WORD", "stomach"): ("CT", "abdomen", "stomach"),
    ("CRLM", "liver"): ("CT", "abdomen", "liver"),
    ("HCC-TACE", "liver"): ("CT", "abdomen", "liver"),
    ("CRLM", "liver_tumor"): ("CT", "liver", "tumor"),
    ("HCC-TACE", "liver_tumor"): ("CT", "liver", "tumor"),
    ("CHAOS", "kidney_left"): ("MRI", "abdomen", "left kidney"),
    ("CHAOS", "kidney_right"): ("MRI", "abdomen", "right kidney"),
    ("CHAOS", "liver"): ("MRI", "abdomen", "liver"),
    ("CHAOS", "spleen"): ("MRI", "abdomen", "spleen"),
    ("MnM2", "heart_left_ventricular_myocardium"): ("MRI", "heart", "myocardium"),
    ("MnM2", "heart_ventricle_left"): ("MRI", "heart", "left heart ventricle"),
    ("MnM2", "heart_ventricle_right"): ("MRI", "heart", "right heart ventricle"),
    ("CVC-ClinicDB", "polyp"): ("endoscope", "", "polyp"),
    ("Kvasir-SEG", "polyp"): ("endoscope", "", "polyp"),
    ("PH2", "skin_lesion"): ("dermoscopy", "skin", "lesion"),
    ("PH2", "melanoma"): ("dermoscopy", "skin", "melanoma"),
}

#: Why notable categories are left out (others: no BiomedParse target in that modality).
UNCOVERED_NOTES: Dict[Tuple[str, str], str] = {
    ("IMIS-US3D(DATA_)", "breast_tumor"): "BiomedParse's breast-ultrasound targets are 'benign tumor' / 'malignant tumor' (BUSI); the class is not given",
    ("PathTile", "prostate_cancer"): "no prostate-cancer pathology target",
    ("MMWHS", "heart_ascending_aorta"): "no CT cardiac targets ('aorta' is the abdominal-CT aorta)",
    ("WORD", "colon"): "no colon organ target (CT colon site has 'tumor' only)",
}

TIERS: Tuple[str, ...] = ("exact", "synonym")
PROMPT_STYLES: Tuple[str, ...] = ("target", "target_site_modality")


@dataclass(frozen=True)
class BPPrompt:
    """Resolved BiomedParse prompt for one item."""

    target: str
    site: str
    modality: str
    tier: str

    def text(self, style: str = "target") -> str:
        """``target`` (official examples) or ``f"{target} in {site} {modality}"`` (training sentences)."""
        if style == "target":
            return self.target
        if style == "target_site_modality":
            return f"{self.target} in {self.site} {self.modality}"
        raise ValueError(f"style must be one of {PROMPT_STYLES}")


def parse_biomedparse_id(item_id: str) -> Optional[Tuple[str, str, str]]:
    """``(modality, site, target)`` from a BiomedParseData-style mask name, else ``None``."""
    m = _ID_RE.match(item_id)
    if m is None:
        return None
    return m.group("mod"), m.group("site"), m.group("target").replace("_", " ")


def resolve(item: Mapping[str, Any]) -> Optional[BPPrompt]:
    """The BiomedParse prompt for ``item`` (``None`` = not covered)."""
    if item.get("source_family") == "BiomedParse":
        parsed = parse_biomedparse_id(str(item["item_id"]))
        if parsed is not None:
            return BPPrompt(parsed[2], parsed[1], parsed[0], "exact")
    syn = SYNONYMS.get((str(item.get("source_dataset")), str(item.get("category"))))
    if syn is not None:
        return BPPrompt(syn[2], syn[1], syn[0], "synonym")
    return None


_SITE_KEY = {"heart": "Cardiac", "cardiac": "Cardiac"}


def pvalue_candidates(p: BPPrompt) -> List[Tuple[str, str]]:
    """Ordered ``(target_dist key, target)`` candidates for ``p`` (first present wins)."""
    mod, site, t = p.modality, p.site.lower(), p.target
    if mod in ("pathology", "endoscope", "fundus", "dermoscopy", "OCT"):
        return [({"pathology": "Pathology", "endoscope": "Endoscopy", "fundus": "Fundus",
                  "dermoscopy": "Dermoscopy", "OCT": "OCT"}[mod], t)]
    mod_key = {"ultrasound": "Ultrasound", "mammography": "Mammography"}.get(mod, mod)
    site_key = _SITE_KEY.get(site, site.capitalize())
    if mod == "CT" and site == "lung":
        site_key = "Chest"
    out = [(f"{mod_key}-{site_key}", t)] if site_key else []
    if mod == "CT" and site == "liver" and t == "liver":
        out.append(("CT-Abdomen", "liver (non abdomen window)"))
    return out


def pvalue_target(p: BPPrompt, targets: Mapping[str, Iterable[str]]) -> Optional[Tuple[str, str]]:
    """First candidate of :func:`pvalue_candidates` listed in ``targets`` (a loaded target_dist)."""
    for key, t in pvalue_candidates(p):
        if key in targets and t in set(targets[key]):
            return key, t
    return None


def vocabulary_evidence(items: Iterable[Mapping[str, Any]]) -> Dict[Tuple[str, str], set]:
    """``(modality, site) -> {targets}`` seen in BiomedParse-family ids (BiomedParseData names)."""
    ev: Dict[Tuple[str, str], set] = {}
    for it in items:
        if it.get("source_family") == "BiomedParse":
            parsed = parse_biomedparse_id(str(it["item_id"]))
            if parsed:
                ev.setdefault((parsed[0], parsed[1]), set()).add(parsed[2])
    return ev


# --------------------------------------------------------------------------- report

_GROUP_KEYS = ("modality", "category", "source_dataset")


def mapping_rows(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """One row per (modality, category, source_dataset) group, sorted."""
    groups: "OrderedDict[Tuple[str, str, str], List[Mapping[str, Any]]]" = OrderedDict()
    for it in sorted(items, key=lambda i: tuple(str(i.get(k)) for k in _GROUP_KEYS)):
        groups.setdefault(tuple(str(it.get(k)) for k in _GROUP_KEYS), []).append(it)
    rows = []
    for (modality, category, source), members in groups.items():
        prompts = [resolve(it) for it in members]
        tiers = {p.tier if p else "none" for p in prompts}
        targets = sorted({p.target for p in prompts if p})
        sites = sorted({p.site for p in prompts if p})
        mods = sorted({p.modality for p in prompts if p})
        pv = sorted({"/".join(pt) for p in prompts if p for pt in [pvalue_target(p, GITHUB_TARGET_DIST_TARGETS)] if pt})
        n_pv = sum(1 for p in prompts if p and pvalue_target(p, GITHUB_TARGET_DIST_TARGETS))
        note = UNCOVERED_NOTES.get((source, category), "")
        if not targets and not note:
            note = "no BiomedParse v1 target for this structure in this modality"
        if any(p and p.modality == "CT" and p.site == "liver" and p.target == "liver" for p in prompts):
            note = "p-value key assumed: CT_liver images (liver window) -> CT-Abdomen 'liver (non abdomen window)'"
        rows.append({
            "modality": modality, "category": category, "source_dataset": source,
            "source_family": "|".join(sorted({str(m.get("source_family")) for m in members})),
            "group6": "|".join(sorted({str(m.get("group6")) for m in members})),
            "n_items": len(members),
            "n_clean_BiomedParse": sum(bool(m.get("clean_BiomedParse")) for m in members),
            "tier": "|".join(sorted(tiers)),
            "bp_target": "|".join(targets), "bp_site": "|".join(sites), "bp_modality": "|".join(mods),
            "pvalue_key_target_github": "|".join(pv), "n_with_pvalue_github": n_pv,
            "note": note,
        })
    return rows


def coverage_summary(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_tier: Counter = Counter()
    by_group: Dict[str, Counter] = {}
    subsets: Dict[str, Counter] = {"all": Counter(), "clean_BiomedParse": Counter(), "clean_shared_strict": Counter()}
    for it in items:
        p = resolve(it)
        tier = p.tier if p else "none"
        pv = bool(p and pvalue_target(p, GITHUB_TARGET_DIST_TARGETS))
        by_tier[tier] += 1
        by_tier["pvalue"] += pv
        g = by_group.setdefault(str(it.get("group6")), Counter())
        g["n"] += 1
        g[tier] += 1
        g["pvalue"] += pv
        for name, c in subsets.items():
            if name == "all" or it.get(name):
                c["n"] += 1
                c[tier] += 1
                c["pvalue"] += pv
    return {"n_items": len(items), "by_tier": dict(by_tier), "by_group6": {k: dict(v) for k, v in sorted(by_group.items())},
            "subsets": {k: dict(v) for k, v in subsets.items()}}


def _pct(a: int, b: int) -> str:
    return f"{a:,} ({100.0 * a / b:.1f}%)" if b else "0"


def coverage_markdown(items: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]) -> str:
    s = coverage_summary(items)
    n = s["n_items"]
    t = s["by_tier"]
    covered = t.get("exact", 0) + t.get("synonym", 0)
    lines = [
        "# BiomedParse v1 oracle: category mapping coverage",
        "",
        "Generated by `python -m inference.biomedparse_oracle.vocab --write` from `benchmark/items.jsonl`; do not edit by hand.",
        f"Mapping rules: `inference/biomedparse_oracle/vocab.py`. Per-group table: `category_map.csv`.",
        "",
        "## Totals",
        "",
        "| | Items |",
        "|---|---|",
        f"| Test items | {n:,} |",
        f"| Covered, exact (BiomedParseData target name read from the item id) | {_pct(t.get('exact', 0), n)} |",
        f"| Covered, synonym (same target under another name, see `SYNONYMS`) | {_pct(t.get('synonym', 0), n)} |",
        f"| **Covered in total (these are run)** | **{_pct(covered, n)}** |",
        f"| Not covered (not run) | {_pct(t.get('none', 0), n)} |",
        f"| Covered with a p-value target in the GitHub `target_dist.json` | {_pct(t.get('pvalue', 0), n)} |",
        "",
        "The p-value row uses the GitHub LFS copy of `target_dist.json`; runs use the HF copy "
        f"(`{BP_REPO}@{BP_HF_REVISION[:8]}`), which is a different file, and record their own count in "
        "`meta.json[\"x_pvalue_coverage\"]`. Items without a p-value target still get a mask; `presence_pvalue` is null.",
        "",
        "## By calibration cell (group6)",
        "",
        "| group6 | Items | Exact | Synonym | Covered | With p-value (GitHub copy) |",
        "|---|---|---|---|---|---|",
    ]
    for g, c in s["by_group6"].items():
        cov = c.get("exact", 0) + c.get("synonym", 0)
        lines.append(f"| {g} | {c['n']:,} | {c.get('exact', 0):,} | {c.get('synonym', 0):,} | {_pct(cov, c['n'])} | {c.get('pvalue', 0):,} |")
    lines += ["", "## Clean subsets", "", "| Subset | Items | Covered | With p-value (GitHub copy) |", "|---|---|---|---|"]
    for name, c in s["subsets"].items():
        cov = c.get("exact", 0) + c.get("synonym", 0)
        lines.append(f"| {name} | {c.get('n', 0):,} | {_pct(cov, c.get('n', 0))} | {c.get('pvalue', 0):,} |")
    syn = [r for r in rows if "synonym" in r["tier"]]
    lines += ["", "## Synonym mappings", "", "| Modality | U-MRG category | Source | Items | BiomedParse target (site, modality) |",
              "|---|---|---|---|---|"]
    for r in syn:
        lines.append(f"| {r['modality']} | `{r['category']}` | {r['source_dataset']} | {r['n_items']} | "
                     f"`{r['bp_target']}` ({r['bp_site'] or '-'}, {r['bp_modality']}) |")
    none = [r for r in rows if r["tier"] == "none"]
    lines += ["", "## Not covered", "", "| Modality | U-MRG category | Source | Items | Reason |", "|---|---|---|---|---|"]
    for r in none:
        lines.append(f"| {r['modality']} | `{r['category']}` | {r['source_dataset']} | {r['n_items']} | {r['note']} |")
    lines.append("")
    return "\n".join(lines)


def rows_to_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main(argv: Optional[List[str]] = None) -> int:
    from inference.common.items import read_items

    ap = argparse.ArgumentParser(prog="python -m inference.biomedparse_oracle.vocab", description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", default=None, help="items.jsonl (default: $RG_ITEMS_PATH or benchmark/items.jsonl)")
    ap.add_argument("--write", action="store_true", help="write category_map.csv and coverage.md")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent), help="where --write puts the files")
    args = ap.parse_args(argv)
    items = read_items(args.items)
    rows = mapping_rows(items)
    if args.write:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "category_map.csv").write_text(rows_to_csv(rows), encoding="utf-8")
        (out / "coverage.md").write_text(coverage_markdown(items, rows), encoding="utf-8")
    print(json.dumps(coverage_summary(items), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
