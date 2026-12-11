"""Loading runs and scores into the per-item tables every analysis uses.

A run directory ``runs/<model>/<run_id>/`` (``schema/predictions.md``) is scored by
``python -m benchmark.score`` into ``<run_dir>/scores.parquet``. :func:`load_model_runs` reads
both and assigns each run a **role** from its model name (:data:`MODEL_ROLES`; overridable):

=================  ==============================  =============================================
Role               Model (``meta.json`` ``model``)  Use (plan)
=================  ==============================  =============================================
``soft``           ``medreasoner-soft-7b``          primary subject: pillars 1-3 (Sec. 3.1)
``hard``           ``medreasoner-hard-7b``          H2 ranked set; Hard replication if K = 8
``medplib``        ``medplib-7b-2e``                H2 ranked set; H7 end-to-end
``lisa``           ``lisa-7b-v1``                   H2 ranked set; H7 end-to-end
``citrus``         ``citrus-v-8b``                  only if included (Sec. 3.2)
``oracle``         ``medsam2-oracle-box``           reference, not ranked (Sec. 9.3, H7)
``biomedparse``    ``biomedparse-oracle-text``      reference on its mapped items (Sec. 9.3)
=================  ==============================  =============================================

Runs whose ``meta.json`` ``image_variant`` is ``"colour-restored"`` are colour runs (Sec. 9.4),
used only by the colour analysis. The item table is :func:`rgcal.analysis.load_items` (the
packaged ``items.jsonl`` with rule V and the plan's analysis columns; Sec. 2.3), with ``group``
(group6) and ``cluster`` (rule-V ``volume_group``) columns.

:func:`pillar2_table` builds the per-item table of a run as :func:`rgcal.analysis.analyze` does
(``build_table``: items x greedy Dice x sample-0 signals, forced abstentions for items without a
non-empty greedy mask, Sec. 6.2) and adds the plan signals of :mod:`analysis.signals`. Unlike
``build_table`` it keeps items without a score row, as forced abstentions with Dice 0
(:func:`missing_items` lists them).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rgcal.analysis import build_table, confidence_scores, load_dice, load_items, load_table
from rgcal.predictions import Run, load_run

from .plan import TAU
from .signals import PLAN_ORIENTATION, plan_signal_table

__all__ = [
    "MODEL_ROLES",
    "RANKED_ROLES",
    "END_TO_END_ROLES",
    "MEDREASONER_ROLES",
    "CLEAN_COLUMN",
    "ModelRun",
    "role_of",
    "load_model_runs",
    "analysis_items",
    "greedy_scores",
    "pillar2_table",
    "missing_items",
    "confidence",
    "forced_abstention",
    "signal_available",
    "subset_rows",
    "describe_run",
]

MODEL_ROLES: dict[str, str] = {
    "medreasoner-soft-7b": "soft",
    "medreasoner-hard-7b": "hard",
    "medplib-7b-2e": "medplib",
    "lisa-7b-v1": "lisa",
    "citrus-v-8b": "citrus",
    "medsam2-oracle-box": "oracle",
    "biomedparse-oracle-text": "biomedparse",
}
#: H2 ranked set (Sec. 9.2); ``citrus`` only when included (Sec. 3.2).
RANKED_ROLES: tuple[str, ...] = ("soft", "hard", "medplib", "lisa", "citrus")
#: End-to-end models of H7 (Sec. 11.5).
END_TO_END_ROLES: tuple[str, ...] = ("medplib", "lisa", "citrus")
MEDREASONER_ROLES: tuple[str, ...] = ("soft", "hard")
#: Each role's own clean subset (``None``: no training-data exposure or unknown; Sec. 2.4, 9.2).
CLEAN_COLUMN: dict[str, str | None] = {
    "soft": "clean_MedReasoner", "hard": "clean_MedReasoner", "medplib": "clean_MedPLIB", "lisa": None,
    "citrus": None, "oracle": None, "biomedparse": "clean_BiomedParse",
}


@dataclass(eq=False)
class ModelRun:
    """One scored run: the loaded :class:`rgcal.predictions.Run`, its role, its sample-0 score
    rows (indexed by ``item_id``) and its image variant."""

    run: Run
    role: str
    scores: pd.DataFrame
    image_variant: str = "released-grey"
    notes: list[str] = field(default_factory=list)

    @property
    def model(self) -> str:
        return self.run.model

    @property
    def run_id(self) -> str:
        return self.run.run_id

    @property
    def label(self) -> str:
        return f"{self.model}/{self.run_id}"

    @property
    def is_colour(self) -> bool:
        return self.image_variant == "colour-restored"

    @property
    def has_samples(self) -> bool:
        recs = self.run.records
        return bool(len(recs)) and bool((recs["sample_idx"] > 0).any())


def role_of(model: str, overrides: Mapping[str, str] | None = None) -> str:
    """Role of a model name (``overrides`` first); ``"other"`` for unknown models."""
    if overrides and model in overrides:
        return str(overrides[model])
    return MODEL_ROLES.get(model, "other")


def greedy_scores(scores: pd.DataFrame | str | Path, run: Run) -> pd.DataFrame:
    """Sample-0 rows of a score table for one run (matched on ``model`` and ``run_id`` when the
    table has them, as :func:`rgcal.analysis.load_dice`), indexed by ``item_id``."""
    df = load_table(scores)
    if "id" in df.columns and "item_id" not in df.columns:
        df = df.rename(columns={"id": "item_id"})
    if "sample_idx" in df.columns:
        df = df[df["sample_idx"] == 0]
    if "model" in df.columns:
        df = df[df["model"].astype(str) == run.model]
    if "run_id" in df.columns:
        df = df[df["run_id"].astype(str) == run.run_id]
    df = df.assign(item_id=df["item_id"].astype(str))
    if df["item_id"].duplicated().any():
        raise ValueError(f"several sample-0 score rows per item for {run.model}/{run.run_id}")
    return df.set_index("item_id")


def load_model_runs(
    run_dirs: Sequence[str | Path],
    *,
    scores: Mapping[str, str | Path] | None = None,
    roles: Mapping[str, str] | None = None,
) -> list[ModelRun]:
    """Load runs and their ``scores.parquet``.

    ``scores`` maps a run directory (as given) to a score table path; default
    ``<run_dir>/scores.parquet``. ``roles`` maps model names to roles (default
    :data:`MODEL_ROLES`). A ``(model, run_id, image_variant)`` triple may occur once.
    """
    out: list[ModelRun] = []
    seen: set[tuple[str, str, str]] = set()
    for rd in run_dirs:
        run = load_run(rd)
        sp = Path((scores or {}).get(str(rd), Path(rd) / "scores.parquet"))
        if not sp.exists():
            raise FileNotFoundError(f"{sp}: score the run first (python -m benchmark.score {rd})")
        variant = str(run.meta.get("image_variant") or "released-grey")
        key = (run.model, run.run_id, variant)
        if key in seen:
            raise ValueError(f"run passed twice: {key}")
        seen.add(key)
        out.append(ModelRun(run=run, role=role_of(run.model, roles), scores=greedy_scores(sp, run),
                            image_variant=variant))
    return out


def analysis_items(*, rule_v: bool = True, items: pd.DataFrame | str | Path | None = None) -> pd.DataFrame:
    """The plan's item table (rule V by default) with ``group`` and ``cluster`` columns."""
    return load_items(items, rule_v=rule_v)


def forced_abstention(table: pd.DataFrame) -> np.ndarray:
    """Items without a non-empty greedy mask (``mask_empty`` true or no sample-0 record;
    Sec. 6.2), as :func:`rgcal.analysis.analyze` defines them."""
    if "mask_empty" not in table:
        return np.ones(len(table), dtype=bool)
    return table["mask_empty"].to_numpy(dtype=float) != 0.0


def pillar2_table(
    mr: ModelRun,
    items: pd.DataFrame,
    *,
    tau: float = TAU,
    multisample: bool = True,
    side_files: bool = True,
    notes: list[str] | None = None,
) -> pd.DataFrame:
    """Per-item table of one run for pillars 2-3: :func:`rgcal.analysis.build_table` (items x
    greedy Dice, sample-0 signals) plus the plan signals, ``forced_abstention`` and the loss
    ``1{dice < tau}``. Every item column of ``items`` is carried along.

    Every item of ``items`` stays in the table (Sec. 6.2: coverage is computed over all items).
    An item without a sample-0 score row (no prediction record: an incomplete run or a persistent
    failure) gets Dice 0, ``has_score_row = False`` and is a forced abstention, as in pillar 1
    (:func:`analysis.pillar1.metric_frame`); ``build_table`` alone would drop it. The count goes
    to ``notes``; :func:`missing_items` lists the IDs."""
    notes = notes if notes is not None else mr.notes
    dice = load_dice(mr.scores.reset_index(), None)
    missing = missing_items(mr, items)
    if missing:
        notes.append(f"{mr.label}: {len(missing)} item(s) without a sample-0 score row kept as forced abstentions "
                     "with Dice 0 (Sec. 6.2)")
        dice = pd.concat([dice, pd.Series(0.0, index=pd.Index(missing, name=dice.index.name))])
    table = build_table(mr.run, items, dice, multisample=False, notes=notes)
    table["has_score_row"] = ~table["item_id"].astype(str).isin(set(missing))
    sig = plan_signal_table(mr.run, list(table["item_id"]), multisample=multisample, side_files=side_files,
                            notes=notes)
    new = [c for c in sig.columns if c not in table.columns]
    table = table.merge(sig[new], left_on="item_id", right_index=True, how="left")
    extra = [c for c in items.columns if c not in table.columns]
    table = table.merge(items[["item_id", *extra]], on="item_id", how="left")
    table["forced_abstention"] = forced_abstention(table) | ~table["has_score_row"].to_numpy(dtype=bool)
    table["loss"] = (table["dice"].to_numpy(dtype=float) < float(tau)).astype(float)
    return table


def missing_items(mr: ModelRun, items: pd.DataFrame) -> list[str]:
    """Item IDs of ``items`` without a sample-0 score row in ``mr`` (in ``items`` order). For a
    complete run this is empty; BiomedParse lacks its unmapped items by design (Sec. 3.2)."""
    ids = items["item_id"].astype(str)
    have = set(mr.scores.index.astype(str))
    return [i for i in ids if i not in have]


def confidence(table: pd.DataFrame, signal: str, *, forced: bool = True) -> np.ndarray:
    """Confidence of a plan signal (or any rgcal signal) as :func:`rgcal.analysis.confidence_scores`
    builds it: NaN -> ``-inf``, forced abstentions ``-inf`` (``forced=False``: the "always answer"
    sensitivity analysis of Sec. 6.2 keeps the signal value)."""
    if signal not in table:
        return np.full(len(table), -np.inf)
    work = table if forced else table.drop(columns=["forced_abstention"], errors="ignore")
    return confidence_scores(work, signal, orientation_overrides=PLAN_ORIENTATION)


def signal_available(table: pd.DataFrame, signal: str) -> bool:
    """A signal is usable when it has at least two distinct finite values."""
    if signal not in table:
        return False
    v = pd.to_numeric(table[signal], errors="coerce")
    return bool(v[np.isfinite(v)].nunique() >= 2)


def subset_rows(table: pd.DataFrame, subset: str | None) -> pd.DataFrame:
    """Rows of ``subset`` (a boolean item column; ``None``/``"full"``: all rows)."""
    if subset in (None, "full"):
        return table.reset_index(drop=True)
    if subset not in table:
        raise ValueError(f"subset column {subset!r} not in the table")
    return table[table[subset].astype(bool)].reset_index(drop=True)


def describe_run(mr: ModelRun) -> dict[str, Any]:
    """Identity of a run for outputs."""
    return {"model": mr.model, "run_id": mr.run_id, "role": mr.role, "image_variant": mr.image_variant,
            "run_dir": str(mr.run.run_dir)}
