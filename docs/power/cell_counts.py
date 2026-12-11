"""Calibration-cell sizes for the selective-risk guarantee on U-MRG-14K test.

Reads the per-item audit flags (one row per test item) and reports, for each
evaluation subset and each of the six pre-registered calibration cells
("group6"), the number of items, the number of volume/patient/video groups,
and the calibration size under the pre-registered design:

* the exchangeable unit is the volume group;
* volume groups are split 50/50 into calibration and deployment halves,
  stratified by group6 cell;
* exactly one item is drawn per calibration volume, so the calibration size of
  a cell is floor(G_cell / 2) volume groups (the deployment half receives
  ceil(G_cell / 2)).

It also reports, for each (alpha, delta) on the pre-registered grid, the
minimum number of *answered* calibration items needed to certify anything with
zero observed errors, m0 = ceil(log(delta) / log(1 - alpha)).

With ``--overrides`` (``video_source_overrides.csv`` from ``video_sources.py``,
rule V of the plan), the overridden items get their video-level
``volume_group`` and exposure flags, and the clean-subset flags are recomputed
from the exposure flags with the audit's definitions (checked against the
CSV's own clean flags before the override is applied).

Usage::

    .venv/bin/python -I docs/power/cell_counts.py \
        --flags "<path>/umrg_test_item_flags.csv" \
        --overrides docs/power/outputs/video_source_overrides.csv --out docs/power/outputs
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

#: Pre-registered mapping from U-MRG modality labels to the six calibration cells.
GROUP6: dict[str, str] = {
    "CT": "CT",
    "MRI": "MRI",
    "X-ray": "XR+MG",
    "Digital Mammography": "XR+MG",
    "Endoscopy": "ENDO+DERM+FUNDUS+OCT",
    "Dermoscopy": "ENDO+DERM+FUNDUS+OCT",
    "Fundus": "ENDO+DERM+FUNDUS+OCT",
    "OCT": "ENDO+DERM+FUNDUS+OCT",
    "Pathology": "PATH",
    "Ultrasound": "US",
}
CELL_ORDER: list[str] = ["CT", "MRI", "XR+MG", "ENDO+DERM+FUNDUS+OCT", "PATH", "US"]

#: Evaluation subsets: name -> column in the flags CSV (None = all items).
SUBSETS: dict[str, str | None] = {
    "full": None,
    "MedReasoner_trainvol_removed": "__umrg_train_clean__",
    "clean_MedReasoner": "clean_MedReasoner",
    "clean_MedPLIB": "clean_MedPLIB",
    "clean_BiomedParse": "clean_BiomedParse",
    "clean_shared_strict": "clean_shared_strict",
    # Sensitivity analysis S-video: also drop the 2-D colonoscopy sources without a video key.
    "clean_MedReasoner_novideo": "__clean_MedReasoner_novideo__",
    "clean_shared_strict_novideo": "__clean_shared_strict_novideo__",
}

#: 2-D colonoscopy sources whose IDs carry no (or only a partial) video key (plan S2.3, S-video).
NO_VIDEO_KEY_SOURCES: tuple[str, ...] = ("Kvasir-SEG", "NeoPolyp", "PolypGen")

ALPHAS: list[float] = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
DELTAS: list[float] = [0.05, 0.10]


def m0(alpha: float, delta: float) -> int:
    """Smallest answered-count that can certify risk <= alpha at level delta with 0 errors."""
    return math.ceil(math.log(delta) / math.log(1.0 - alpha))


def recompute_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean-subset flags from the exposure flags (definitions as in benchmark/README.md S3)."""
    out = df.copy()
    out["clean_MedReasoner"] = ((out["umrg_train_same_volume"] == 0)
                                & (out["lingshu_source_dataset"] == 0)).astype(int)
    out["clean_MedPLIB"] = (out["mecovqa_same_volume"] == 0).astype(int)
    out["clean_BiomedParse"] = (out["biomedparse_split_unverified"] == 0).astype(int)
    out["clean_UniBiomed"] = ((out["clean_BiomedParse"] == 1)
                              & (out["unibiomed_dataset_exposed"] == 0)).astype(int)
    out["clean_shared_strict"] = ((out["clean_MedReasoner"] == 1) & (out["clean_MedPLIB"] == 1)
                                  & (out["clean_UniBiomed"] == 1)).astype(int)
    return out


def apply_overrides(df: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    """Apply rule-V group/exposure overrides and recompute the clean flags."""
    cols = ["clean_MedReasoner", "clean_MedPLIB", "clean_BiomedParse", "clean_UniBiomed", "clean_shared_strict"]
    check = recompute_clean(df)
    bad = [c for c in cols if not (check[c] == df[c]).all()]
    if bad:
        raise ValueError(f"clean-flag definitions do not reproduce the CSV for {bad}")
    unknown = set(overrides["id"]) - set(df["id"])
    if unknown:
        raise ValueError(f"override ids not in the flags CSV, e.g. {sorted(unknown)[:3]}")
    out = df.set_index("id")
    ov = overrides.set_index("id")
    for col in ["volume_group", "umrg_train_same_volume", "mecovqa_same_volume"]:
        out.loc[ov.index, col] = ov[col]
    return recompute_clean(out.reset_index())


def load_flags(path: Path, overrides: Path | None = None) -> pd.DataFrame:
    """Load the audit flags (plus rule-V overrides) and attach the group6 cell; check groups are single-modality."""
    df = pd.read_csv(path)
    if overrides is not None:
        df = apply_overrides(df, pd.read_csv(overrides))
    df["cell"] = df["modality"].map(GROUP6)
    if df["cell"].isna().any():
        missing = sorted(df.loc[df["cell"].isna(), "modality"].unique())
        raise ValueError(f"unmapped modalities: {missing}")
    n_cells_per_group = df.groupby("volume_group")["cell"].nunique()
    if (n_cells_per_group > 1).any():
        bad = n_cells_per_group[n_cells_per_group > 1].index.tolist()[:5]
        raise ValueError(f"volume groups spanning several cells, e.g. {bad}")
    df["__umrg_train_clean__"] = 1 - df["umrg_train_same_volume"]
    novideo = df["source_dataset"].isin(NO_VIDEO_KEY_SOURCES)
    df["__clean_MedReasoner_novideo__"] = ((df["clean_MedReasoner"] == 1) & ~novideo).astype(int)
    df["__clean_shared_strict_novideo__"] = ((df["clean_shared_strict"] == 1) & ~novideo).astype(int)
    return df


def cell_table(df: pd.DataFrame) -> pd.DataFrame:
    """Items, groups and calibration size per (subset, cell), plus a pooled row."""
    rows: list[dict[str, object]] = []
    for subset, col in SUBSETS.items():
        sub = df if col is None else df[df[col] == 1]
        for cell in CELL_ORDER + ["POOLED"]:
            part = sub if cell == "POOLED" else sub[sub["cell"] == cell]
            groups_per_cell = part.groupby("cell")["volume_group"].nunique()
            n_groups = int(part["volume_group"].nunique())
            # Stratified 50/50 split: each cell contributes floor(G_c / 2) calibration volumes.
            n_cal = int(sum(g // 2 for g in groups_per_cell))
            rows.append(
                {
                    "subset": subset,
                    "cell": cell,
                    "items": int(len(part)),
                    "groups": n_groups,
                    "n_cal_one_per_volume": n_cal,
                    "n_test_volumes": n_groups - n_cal,
                    "n_cal_items_if_all_items": int(round(len(part) / 2)),
                }
            )
    return pd.DataFrame(rows)


def m0_table() -> pd.DataFrame:
    """Minimum answered calibration counts m0(alpha, delta)."""
    return pd.DataFrame(
        [{"alpha": a, "delta": d, "m0": m0(a, d)} for a in ALPHAS for d in DELTAS]
    )


def to_markdown(cells: pd.DataFrame, m0s: pd.DataFrame) -> str:
    """Render the tables as Markdown (no external tabulate dependency)."""
    lines: list[str] = ["# Calibration cell sizes (group6, one item per volume)", ""]
    lines.append(
        "Cells: items / volume groups / calibration n (= floor(groups/2) per cell, "
        "one item per calibration volume; stratified 50/50 volume split)."
    )
    lines.append("")
    header = "| subset | " + " | ".join(CELL_ORDER + ["POOLED"]) + " |"
    lines += [header, "|" + "---|" * (len(CELL_ORDER) + 2)]
    for subset in SUBSETS:
        part = cells[cells["subset"] == subset].set_index("cell")
        vals = [
            f"{part.loc[c, 'items']} / {part.loc[c, 'groups']} / **{part.loc[c, 'n_cal_one_per_volume']}**"
            for c in CELL_ORDER + ["POOLED"]
        ]
        lines.append(f"| {subset} | " + " | ".join(vals) + " |")
    lines += ["", "## m0(alpha, delta): answered calibration items needed with zero errors", ""]
    lines += ["| alpha | m0 (delta=0.05) | m0 (delta=0.10) |", "|---|---|---|"]
    for a in ALPHAS:
        r = m0s[m0s["alpha"] == a].set_index("delta")["m0"]
        lines.append(f"| {a:.2f} | {r[0.05]} | {r[0.10]} |")
    lines += [
        "",
        "A cell can certify a non-zero coverage c only if c * n_cal >= m0, so cells with",
        "n_cal < m0 are uncertifiable at that (alpha, delta) whatever the signal.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--flags", type=Path, required=True, help="umrg_test_item_flags.csv")
    ap.add_argument("--overrides", type=Path, default=None,
                    help="video_source_overrides.csv from video_sources.py (rule V); omit for the raw audit flags")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = load_flags(args.flags, args.overrides)
    cells = cell_table(df)
    m0s = m0_table()
    cells.to_csv(args.out / "cell_counts.csv", index=False)
    m0s.to_csv(args.out / "m0_table.csv", index=False)
    (args.out / "cell_counts.md").write_text(to_markdown(cells, m0s))
    print(to_markdown(cells, m0s))


if __name__ == "__main__":
    main()
