"""Item table of the corrected U-MRG-14K test split (``benchmark/items.jsonl``).

One JSON object per test item, sorted by ``row_idx``. The field list and meaning are documented
in ``benchmark/README.md``; :data:`ITEM_FIELDS` fixes their order. :func:`load_items` returns the
file as it is (the audit's grouping and flags), which the scorer and the adapters use.

Analysis table (rule V)
-----------------------
The analysis plan (``docs/analysis_plan.md`` Sec. 2.3) uses **video-level groups** for the 2-D
colonoscopy sources whose frames are consecutive video frames (rule V): the 20 CVC-ClinicDB test
frames form one group ``CVC-ClinicDB|all`` (U-MRG-train and MeCoVQA exposed), and the PolypGen
items with a video key in their ID are grouped by video. The 27 overrides are in
``docs/power/outputs/video_source_overrides.csv`` (:data:`RULE_V_OVERRIDES_PATH`), written by
``docs/power/video_sources.py``. ``items.jsonl`` is hashed in the pre-registration manifest and
is never edited; :func:`apply_rule_v` applies the overrides on top of it (``volume_group``,
``umrg_train_same_volume``, ``mecovqa_same_volume``) and recomputes the clean-subset flags from
the exposure flags with the audit's definitions (:func:`clean_flags`, ``benchmark/README.md``
Sec. 3), exactly as the frozen ``docs/power/cell_counts.py`` does. **Every analysis of the plan
uses this table** (Sec. 2.1, 2.3); the package grouping appears only in the audit table and in
the "audit grouping" sensitivity analyses.

:func:`load_analysis_items` returns it as a ``pandas.DataFrame`` with the derived analysis columns
of :data:`ANALYSIS_COLUMNS`: one boolean column per evaluation subset of plan Sec. 2.4 that is not
already an item field (``full``, ``MedReasoner_trainvol_removed`` and the S-video variants), and
the U-MRG-6K partition of Sec. 2.6 (``umrg6k_half``, ``umrg6k_shared``). With rule V it
reproduces ``docs/power/outputs/cell_counts.csv`` exactly (``tests/test_benchmark_rule_v.py``).
pandas is imported only by these functions.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

IMAGE_SIZE: int = 840
"""Every U-MRG-14K test image and mask is 840 x 840 pixels."""

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
ITEMS_PATH: Path = Path(__file__).with_name("items.jsonl")
RULE_V_OVERRIDES_PATH: Path = PROJECT_ROOT / "docs" / "power" / "outputs" / "video_source_overrides.csv"
"""Rule-V overrides (plan Sec. 2.3; hashed in ``docs/power/outputs/prereg_sha256.txt``)."""
UMRG6K_ITEMS_PATH: Path = PROJECT_ROOT / "docs" / "checks" / "umrg6k_items.csv"
"""U-MRG-6K item list (plan Sec. 2.6; hashed): ``umrg6k_role == "test"`` marks the 6K half."""

GROUP6: Mapping[str, str] = {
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
"""U-MRG ``extra_info.modal`` value -> six-cell calibration group (Mondrian cells)."""

GROUP6_ORDER: tuple[str, ...] = ("CT", "MRI", "XR+MG", "ENDO+DERM+FUNDUS+OCT", "PATH", "US")

CONTAMINATION_FLAGS: tuple[str, ...] = (
    "umrg_train_same_volume",
    "mecovqa_same_volume",
    "mecovqa_exact_image",
    "mecovqa_grounding_volume",
    "lingshu_source_dataset",
    "unibiomed_dataset_exposed",
    "biomedparse_split_unverified",
)
"""Per-item exposure flags, copied from the audit's ``umrg_test_item_flags.csv``."""

CLEAN_FLAGS: tuple[str, ...] = (
    "clean_MedReasoner",
    "clean_MedPLIB",
    "clean_BiomedParse",
    "clean_UniBiomed",
    "clean_shared_strict",
)
"""Per-model clean-subset membership. ``clean_shared_strict`` is the AND of the other four."""

ITEM_FIELDS: tuple[str, ...] = (
    "item_id",
    "row_idx",
    "parquet_file",
    "parquet_row",
    "modality",
    "group6",
    "supercategory",
    "category",
    "source_family",
    "source_dataset",
    "volume_group",
    "health",
    "query",
    "prompt_medreasoner",
    "gt_box",
    "gt_points",
    "gt_box_released",
    "gt_points_released",
    "mis_scaled",
    "scale_factor",
    "source_wh",
    "gt_box_from_mask",
    "mask_area",
    "gt_box_iou_mask",
    "gt_points_on_mask",
    *CONTAMINATION_FLAGS,
    *CLEAN_FLAGS,
)


def load_items(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Read ``items.jsonl`` (default: the copy shipped in this package) as a list of dicts."""
    p = Path(path) if path is not None else ITEMS_PATH
    with p.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@lru_cache(maxsize=4)
def _items_by_id_cached(path: str) -> dict[str, dict[str, Any]]:
    return {it["item_id"]: it for it in load_items(path)}


def items_by_id(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """``item_id -> item`` mapping (cached per path; treat the returned dicts as read-only)."""
    return _items_by_id_cached(str(Path(path) if path is not None else ITEMS_PATH))


# --------------------------------------------------------------------------- rule V (analysis table)

RULE_V_FIELDS: tuple[str, ...] = ("volume_group", "umrg_train_same_volume", "mecovqa_same_volume")
"""Item fields that rule V overrides (the CSV holds ``<field>_old`` and ``<field>`` for each)."""

NO_VIDEO_KEY_SOURCES: tuple[str, ...] = ("Kvasir-SEG", "NeoPolyp", "PolypGen")
"""2-D colonoscopy sources with opaque per-image IDs, dropped by the S-video sensitivity analysis
(plan Sec. 2.3, 2.4; ``docs/power/cell_counts.py``)."""

UMRG6K_SOURCE: str = "6K"
UMRG6K_TARGET: str = "complement"

ANALYSIS_SUBSETS: tuple[str, ...] = (
    "full",
    "MedReasoner_trainvol_removed",
    "clean_MedReasoner",
    "clean_MedPLIB",
    "clean_BiomedParse",
    "clean_UniBiomed",
    "clean_shared_strict",
    "mis_scaled",
    "clean_MedReasoner_novideo",
    "clean_shared_strict_novideo",
)
"""Plan Sec. 2.4 evaluation subsets; each is a boolean column of :func:`load_analysis_items`
(usable as ``subset=`` in :func:`rgcal.analyze`)."""

ANALYSIS_COLUMNS: tuple[str, ...] = (
    "full",
    "MedReasoner_trainvol_removed",
    "clean_MedReasoner_novideo",
    "clean_shared_strict_novideo",
    "umrg6k_half",
    "umrg6k_shared",
)
"""Columns :func:`load_analysis_items` adds to the item fields."""

_EXPOSURE_FOR_CLEAN: tuple[str, ...] = (
    "umrg_train_same_volume",
    "lingshu_source_dataset",
    "mecovqa_same_volume",
    "biomedparse_split_unverified",
    "unibiomed_dataset_exposed",
)


def clean_flags(flags: Mapping[str, Any]) -> dict[str, bool]:
    """Clean-subset flags from the exposure flags (``benchmark/README.md`` Sec. 3, the audit's definitions).

    * ``clean_MedReasoner = not umrg_train_same_volume and not lingshu_source_dataset``
    * ``clean_MedPLIB = not mecovqa_same_volume``
    * ``clean_BiomedParse = not biomedparse_split_unverified``
    * ``clean_UniBiomed = clean_BiomedParse and not unibiomed_dataset_exposed``
    * ``clean_shared_strict = clean_MedReasoner and clean_MedPLIB and clean_UniBiomed``
    """
    mr = not flags["umrg_train_same_volume"] and not flags["lingshu_source_dataset"]
    mp = not flags["mecovqa_same_volume"]
    bp = not flags["biomedparse_split_unverified"]
    ub = bp and not flags["unibiomed_dataset_exposed"]
    return {"clean_MedReasoner": bool(mr), "clean_MedPLIB": bool(mp), "clean_BiomedParse": bool(bp),
            "clean_UniBiomed": bool(ub), "clean_shared_strict": bool(mr and mp and ub)}


@lru_cache(maxsize=4)
def _read_overrides(path: str) -> tuple[tuple[str, tuple[tuple[str, Any], ...]], ...]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for row in rows:
        vals: list[tuple[str, Any]] = []
        for field in RULE_V_FIELDS:
            conv = str if field == "volume_group" else (lambda v: int(v))
            vals.append((f"{field}_old", conv(row[f"{field}_old"])))
            vals.append((field, conv(row[field])))
        vals.append(("rule", row.get("rule", "")))
        out.append((row["id"], tuple(vals)))
    return tuple(out)


def rule_v_overrides(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Rule-V overrides as ``item_id -> {"<field>_old": ..., "<field>": ..., "rule": ...}``
    for every field of :data:`RULE_V_FIELDS` (flags as 0/1 ints). Default file:
    :data:`RULE_V_OVERRIDES_PATH` (27 rows)."""
    p = Path(path) if path is not None else RULE_V_OVERRIDES_PATH
    return {iid: dict(vals) for iid, vals in _read_overrides(str(p))}


def _same(a: Any, b: Any, field: str) -> bool:
    if field == "volume_group":
        return str(a) == str(b)
    return int(bool(a)) == int(b)


def apply_rule_v(
    items: "pd.DataFrame",
    overrides: str | Path | Mapping[str, Mapping[str, Any]] | None = None,
    *,
    id_col: str = "item_id",
) -> "pd.DataFrame":
    """Apply the rule-V overrides (plan Sec. 2.3) to an item table; returns a new frame.

    For every row whose ``id_col`` is in the overrides, each field of :data:`RULE_V_FIELDS` that
    the table has is set to its rule-V value; the current value must be either the audit value
    (``<field>_old``) or already the rule-V value, so the function is idempotent and a table that
    already has rule V passes unchanged. ``volume_group`` is required when any override applies.

    If the table has any clean-subset column (:data:`CLEAN_FLAGS`), the clean flags are recomputed
    from the exposure flags with :func:`clean_flags` for every row, after checking that the
    definitions reproduce the stored flags before the override (as ``docs/power/cell_counts.py``
    does); the exposure columns are then required. Column dtypes (bool or 0/1 int) are kept.

    A table without any overridden id (a synthetic table, or a subset without the 27 colonoscopy
    items) is returned unchanged.
    """
    ov = rule_v_overrides(overrides) if overrides is None or isinstance(overrides, (str, Path)) \
        else {str(k): dict(v) for k, v in overrides.items()}
    df = items.copy()
    if id_col not in df.columns:
        raise ValueError(f"item table needs an {id_col!r} column")
    ids = df[id_col].astype(str)
    hit = ids.isin(list(ov)).to_numpy()
    if not hit.any():
        return df
    if "volume_group" not in df.columns:
        raise ValueError("rule V needs the 'volume_group' column (pass rule_v=False to use the table as is)")
    clean_present = [c for c in CLEAN_FLAGS if c in df.columns]
    if clean_present:
        missing = [c for c in _EXPOSURE_FOR_CLEAN if c not in df.columns]
        if missing:
            raise ValueError(f"recomputing the clean flags under rule V needs the exposure columns {missing}")
        before = _clean_frame(df)
        bad = [c for c in clean_present if not (before[c].to_numpy() == df[c].astype(bool).to_numpy()).all()]
        if bad:
            raise ValueError(f"the clean-flag definitions do not reproduce the table's {bad}; "
                             "rule V cannot recompute them")
    rows = df.index[hit]
    for field in RULE_V_FIELDS:
        if field not in df.columns:
            continue
        new_vals = []
        for i in rows:
            o = ov[str(df.at[i, id_col])]
            cur = df.at[i, field]
            if not (_same(cur, o[f"{field}_old"], field) or _same(cur, o[field], field)):
                raise ValueError(f"{df.at[i, id_col]}: {field} = {cur!r} is neither the audit value "
                                 f"{o[f'{field}_old']!r} nor the rule-V value {o[field]!r}")
            new_vals.append(o[field])
        if field == "volume_group":
            df.loc[rows, field] = [str(v) for v in new_vals]
        elif df[field].dtype == bool:
            df.loc[rows, field] = [bool(v) for v in new_vals]
        else:
            df.loc[rows, field] = [int(v) for v in new_vals]
    if clean_present:
        after = _clean_frame(df)
        for c in clean_present:
            df[c] = after[c].to_numpy() if df[c].dtype == bool else after[c].to_numpy().astype(df[c].dtype)
    return df


def _clean_frame(df: "pd.DataFrame") -> "pd.DataFrame":
    """:func:`clean_flags` for every row of ``df`` (vectorised), as a boolean frame."""
    import pandas as pd

    f = {c: df[c].astype(bool).to_numpy() for c in _EXPOSURE_FOR_CLEAN}
    mr = ~f["umrg_train_same_volume"] & ~f["lingshu_source_dataset"]
    mp = ~f["mecovqa_same_volume"]
    bp = ~f["biomedparse_split_unverified"]
    ub = bp & ~f["unibiomed_dataset_exposed"]
    return pd.DataFrame({"clean_MedReasoner": mr, "clean_MedPLIB": mp, "clean_BiomedParse": bp,
                         "clean_UniBiomed": ub, "clean_shared_strict": mr & mp & ub}, index=df.index)


def umrg6k_test_ids(path: str | Path | None = None) -> frozenset[str]:
    """IDs of the 1,297 U-MRG-6K test items (``umrg6k_role == "test"``; plan Sec. 2.6)."""
    p = Path(path) if path is not None else UMRG6K_ITEMS_PATH
    with p.open(newline="", encoding="utf-8") as fh:
        return frozenset(row["id"] for row in csv.DictReader(fh) if row["umrg6k_role"] == "test")


def load_analysis_items(
    path: str | Path | None = None,
    *,
    rule_v: bool = True,
    overrides: str | Path | None = None,
    umrg6k: str | Path | None = None,
) -> "pd.DataFrame":
    """The plan's per-item analysis table: ``items.jsonl`` + rule V + derived analysis columns.

    Parameters
    ----------
    path
        ``items.jsonl`` (default: the packaged one).
    rule_v
        Apply rule V (:func:`apply_rule_v`; default and the plan's choice for every analysis).
        ``False`` gives the audit grouping (package flags), used only for the audit table and the
        "audit grouping" sensitivity analyses.
    overrides, umrg6k
        Override CSV and U-MRG-6K item list (defaults :data:`RULE_V_OVERRIDES_PATH`,
        :data:`UMRG6K_ITEMS_PATH`).

    Returns
    -------
    One row per item, in ``row_idx`` order, with every item field (flags stay ``bool``) plus
    :data:`ANALYSIS_COLUMNS`:

    * ``full``: True for every item;
    * ``MedReasoner_trainvol_removed``: ``not umrg_train_same_volume`` (plan Sec. 2.4);
    * ``clean_MedReasoner_novideo`` / ``clean_shared_strict_novideo``: the S-video variants (the
      clean subset without :data:`NO_VIDEO_KEY_SOURCES`);
    * ``umrg6k_half``: ``"6K"`` for the 1,297 U-MRG-6K test items, ``"complement"`` otherwise;
    * ``umrg6k_shared``: True for items of volume groups with items in both halves (44 groups on
      the full test set under rule V). The H6c populations drop the groups shared *within* the
      population (:func:`rgcal.shift.h6c_population`).

    Raises ``ValueError`` if a volume group spans several group6 cells (as ``cell_counts.py``).
    """
    import pandas as pd

    df = pd.DataFrame(load_items(path))
    if rule_v:
        df = apply_rule_v(df, overrides)
    n_cells = df.groupby("volume_group")["group6"].nunique()
    if (n_cells > 1).any():
        raise ValueError(f"volume groups spanning several group6 cells, e.g. {n_cells[n_cells > 1].index[:5].tolist()}")
    df["full"] = True
    df["MedReasoner_trainvol_removed"] = ~df["umrg_train_same_volume"].astype(bool)
    novideo = df["source_dataset"].isin(NO_VIDEO_KEY_SOURCES)
    df["clean_MedReasoner_novideo"] = df["clean_MedReasoner"].astype(bool) & ~novideo
    df["clean_shared_strict_novideo"] = df["clean_shared_strict"].astype(bool) & ~novideo
    six = umrg6k_test_ids(umrg6k)
    unknown = six - set(df["item_id"])
    if unknown:
        raise ValueError(f"{len(unknown)} U-MRG-6K test ids are not in the item table, e.g. {sorted(unknown)[:3]}")
    df["umrg6k_half"] = [UMRG6K_SOURCE if i in six else UMRG6K_TARGET for i in df["item_id"]]
    halves = df.groupby("volume_group")["umrg6k_half"].nunique()
    df["umrg6k_shared"] = df["volume_group"].map(halves > 1).astype(bool)
    return df

