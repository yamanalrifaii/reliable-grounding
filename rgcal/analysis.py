"""End-to-end analysis: cached predictions + benchmark items + Dice -> tidy tables.

:func:`analyze` joins, for each run directory,

* the benchmark item table (``item_id``, group label, ``volume_group``),
* the per-item Dice of the greedy prediction (``sample_idx = 0``), produced by
  the benchmark scorer, and
* the run's uncertainty signals (sample-0 signals from ``predictions.jsonl``
  plus the multi-sample signals computed from the mask PNGs),

converts each signal to a confidence score (items without a non-empty
greedy mask become forced abstentions, score ``-inf``, as in the analysis
plan, Sec. 6.2), and runs the repeated volume-disjoint split study
(:func:`rgcal.evaluate.evaluate_splits`) for every combination of signal,
cluster mode, calibration scheme, ``alpha`` and ``delta``. ``grid`` selects
the plan's primary certificate (``"deployment"``: fixed grid from the
deployment half's score quantiles, Sec. 10.3) or its sensitivity analysis
(``"calibration"``, the default). On the same splits and calibration units
it runs the guarantees with different semantics of Sec. 10.10 (CRC joint
risk, Conformal Alignment FDR, with their random-signal baselines;
:mod:`rgcal.weaker`). It also computes risk-coverage curves, AURC with
cluster-bootstrap confidence intervals (paired across signals) and,
optionally, the leave-one-group-out shift study.

Input formats
-------------
``items``: ``None`` (the packaged ``benchmark/items.jsonl`` with rule V and the
plan's analysis columns, :func:`benchmark.items.load_analysis_items`), or a
DataFrame or ``.csv``/``.jsonl``/``.parquet`` path with an id column
(``item_id`` or ``id``), a cluster column (default ``volume_group``) and either
a ``group6`` column or a ``modality`` column (mapped with
:func:`rgcal.groups.group6`). **Rule V** (plan Sec. 2.3: video-level groups
for CVC-ClinicDB and PolypGen, clean flags recomputed) is applied by default
to any table that holds the overridden items
(:func:`benchmark.items.apply_rule_v`; idempotent, so a table that already
has it is unchanged); ``rule_v=False`` keeps the table's own grouping (the
plan's "audit grouping" sensitivity analysis). ``subset`` may name a 0/1
column such as ``clean_shared_strict`` to restrict the analysis (``"full"``
needs no column).

``scores``: DataFrame or path with ``item_id`` (or ``id``) and ``dice`` columns
for the greedy prediction. Rows are matched to a run on ``model`` **and**
``run_id`` when the table has both columns (so MedReasoner-Soft and -Hard
runs that share a ``run_id`` stay apart), else on whichever of the two it
has; an optional ``sample_idx`` column is filtered to 0. This is the
scorer's format (``benchmark.score``, ``scores.parquet``), which has both.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from benchmark.items import apply_rule_v, load_analysis_items

from .calibration import certifiability_table
from .evaluate import (
    GridKind,
    aurc,
    cluster_bootstrap,
    evaluate_splits,
    excess_aurc,
    grid_kind,
    leave_one_group_out,
    risk_coverage_curve,
    summarize_splits,
)
from .clusters import Rounding
from .groups import group6_array
from .ltt import PLAN_START_MULT
from .predictions import Run, load_run, signals_frame
from .pvalues import min_certifiable_n
from .seeds import PLAN_SEED
from .signals import SIGNAL_ORIENTATION, compute_multisample_signals, to_confidence
from .weaker import PLAN_CA_LEVEL, PLAN_CRC_ALPHAS, evaluate_weaker_guarantees, summarize_weaker_guarantees

__all__ = [
    "load_table",
    "load_items",
    "load_dice",
    "build_table",
    "confidence_scores",
    "run_key",
    "AnalysisResult",
    "analyze",
]

LossKind = Literal["binary", "continuous"]
EmptyMask = Literal["abstain", "answer"]
SCHEMES: tuple[str, ...] = ("pooled", "mondrian", "mondrian_bonferroni")
#: Pre-registered ``min_accept_frac`` of the calibration-grid configuration (the plan's sensitivity analysis).
DEFAULT_MIN_ACCEPT_FRAC: float = 0.1


# ------------------------------------------------------------------- loading


def load_table(source: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Read a DataFrame from ``.csv``, ``.jsonl``/``.json`` or ``.parquet``."""
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"unsupported table format {path.suffix!r}")


def _id_column(df: pd.DataFrame) -> str:
    for col in ("item_id", "id"):
        if col in df.columns:
            return col
    raise ValueError("table needs an 'item_id' or 'id' column")


def load_items(
    items: pd.DataFrame | str | Path | None = None,
    *,
    group_col: str = "group6",
    cluster_col: str | None = "volume_group",
    subset: str | None = None,
    rule_v: bool = True,
) -> pd.DataFrame:
    """Normalise the benchmark item table to columns ``item_id, group, cluster``
    (other columns are kept). ``cluster_col=None`` makes every item its own
    cluster.

    ``items=None`` loads the packaged table with rule V and the plan's
    analysis columns (:func:`benchmark.items.load_analysis_items`). With
    ``rule_v`` (the default; plan Sec. 2.3) the rule-V overrides are applied
    to a given table before ``subset`` is taken (:func:`benchmark.items.apply_rule_v`;
    a no-op for tables without the 27 overridden items or that already have
    rule V). ``subset="full"`` keeps every item even without a ``full``
    column."""
    if items is None:
        df = load_analysis_items(rule_v=rule_v)
    else:
        df = load_table(items)
        df = df.rename(columns={_id_column(df): "item_id"})
        df["item_id"] = df["item_id"].astype(str)
        if rule_v:
            df = apply_rule_v(df)
    if df["item_id"].duplicated().any():
        raise ValueError("duplicate item ids in the item table")
    if subset is not None and not (subset == "full" and subset not in df):
        if subset not in df:
            raise ValueError(f"subset column {subset!r} not in the item table")
        df = df[df[subset].astype(bool)].copy()
    if group_col in df:
        df["group"] = df[group_col].astype(str)
    elif "modality" in df:
        df["group"] = group6_array(df["modality"])
    else:
        raise ValueError(f"item table needs a {group_col!r} or 'modality' column")
    if cluster_col is None:
        df["cluster"] = df["item_id"]
    elif cluster_col in df:
        df["cluster"] = df[cluster_col].astype(str)
    else:
        raise ValueError(f"item table needs the cluster column {cluster_col!r}")
    return df.reset_index(drop=True)


def run_key(run: Run) -> tuple[str, str]:
    """``(model, run_id)``: the identity of a run (its directory
    ``runs/<model>/<run_id>``). Two runs of different models may share a
    ``run_id``."""
    return run.model, run.run_id


def load_dice(scores: pd.DataFrame | str | Path, run: Run | None = None) -> pd.Series:
    """Per-item Dice of the greedy prediction (Series indexed by ``item_id``).

    With ``run``, rows are selected on ``model`` **and** ``run_id`` when the
    table has both columns (the scorer's format), else on the one it has; a
    table with neither must hold a single run."""
    df = load_table(scores)
    df = df.rename(columns={_id_column(df): "item_id"})
    if "dice" not in df:
        raise ValueError("score table needs a 'dice' column")
    if "sample_idx" in df:
        df = df[df["sample_idx"] == 0]
    if run is not None:
        if "model" in df:
            df = df[df["model"].astype(str) == run.model]
        if "run_id" in df:
            df = df[df["run_id"].astype(str) == run.run_id]
    df = df.assign(item_id=df["item_id"].astype(str))
    if df.empty:
        who = f" for model={run.model!r}, run_id={run.run_id!r}" if run is not None else ""
        raise ValueError(f"no Dice rows{who} in the score table")
    if df["item_id"].duplicated().any():
        who = f" for model={run.model!r}, run_id={run.run_id!r}" if run is not None else ""
        raise ValueError(f"several sample-0 Dice rows per item{who}; the score table must identify runs "
                         "by 'model' and 'run_id' columns")
    return df.set_index("item_id")["dice"].astype(float)


def confidence_scores(
    table: pd.DataFrame, signal: str, *, orientation_overrides: Mapping[str, int] | None = None
) -> np.ndarray:
    """Confidence of ``signal`` exactly as :func:`analyze` builds it from its
    per-item table (``AnalysisResult.data``): :func:`rgcal.signals.to_confidence`
    (NaN -> ``-inf``), and ``-inf`` for forced abstentions (``forced_abstention``
    column, if present)."""
    c = to_confidence(table[signal].to_numpy(dtype=float), signal, overrides=orientation_overrides)
    if "forced_abstention" in table:
        c = np.where(table["forced_abstention"].to_numpy(dtype=bool), -np.inf, c)
    return c


def build_table(
    run: Run,
    items: pd.DataFrame,
    dice: pd.Series,
    *,
    multisample: bool = True,
    notes: list[str] | None = None,
) -> pd.DataFrame:
    """Join items, Dice and signals for one run (inner join on items with a
    Dice value). Items without any prediction record get NaN signals."""
    notes = notes if notes is not None else []
    base = items[["item_id", "group", "cluster"]].copy()
    n0 = len(base)
    base = base[base["item_id"].isin(dice.index)]
    label = _label(run)
    if len(base) < n0:
        notes.append(f"{label}: {n0 - len(base)} item(s) without a Dice value were dropped")
    extra = sorted(set(dice.index) - set(items["item_id"]))
    if extra:
        notes.append(f"{label}: {len(extra)} Dice row(s) for items not in the item table ignored")
    base["dice"] = dice.reindex(base["item_id"]).to_numpy()
    nan_dice = base["dice"].isna()
    if nan_dice.any():
        notes.append(f"{label}: {int(nan_dice.sum())} item(s) with NaN Dice dropped")
        base = base[~nan_dice]
    sig = signals_frame(run, 0)
    if multisample and (run.records["sample_idx"] > 0).any():
        ms = compute_multisample_signals(run, item_ids=list(base["item_id"]))
        sig = sig.join(ms, how="outer")
    table = base.merge(sig, left_on="item_id", right_index=True, how="left")
    missing = int((~base["item_id"].isin(sig.index)).sum())
    if missing:
        notes.append(f"{label}: {missing} item(s) have no sample-0 prediction record")
    table.insert(0, "run_id", run.run_id)
    table.insert(1, "model", run.model)
    return table.reset_index(drop=True)


def _label(run: Run) -> str:
    """``model/run_id`` for notes and figure titles."""
    return f"{run.model}/{run.run_id}"


def _default_signals(table: pd.DataFrame, overrides: Mapping[str, int] | None) -> list[str]:
    known = {**SIGNAL_ORIENTATION, **(overrides or {})}
    out = []
    for col in table.columns:
        if col in known and table[col].dropna().nunique() >= 2:
            out.append(col)
    order = {name: i for i, name in enumerate([*SIGNAL_ORIENTATION, *(overrides or {})])}
    return sorted(out, key=lambda c: order.get(c, len(order)))


# ------------------------------------------------------------------- results


@dataclass(eq=False)
class AnalysisResult:
    """Tidy outputs of :func:`analyze`.

    * ``splits``: one row per run x signal x mode x scheme x alpha x delta x
      split x group (see :func:`rgcal.evaluate.evaluate_splits`).
    * ``summary``: ``splits`` aggregated over splits (violation frequency,
      certified coverage, ...).
    * ``aurc``: AURC and excess AURC per run x signal x group, with
      cluster-bootstrap CIs and the paired difference to ``ref_signal``.
    * ``curves``: pooled risk-coverage curves per run x signal.
    * ``shift`` / ``shift_summary``: leave-one-group-out results (or None).
    * ``weaker`` / ``weaker_summary``: the guarantees with different
      semantics of plan Sec. 10.10 per run x signal x split (CRC joint risk
      at each ``crc_alphas`` level, Conformal Alignment FDR at ``ca_level``,
      with random-signal baselines; :func:`rgcal.weaker.evaluate_weaker_guarantees`),
      on the splits and one-item-per-volume calibration units of the pooled
      ``one_per_cluster`` study; or None with ``weaker=False``.
    * ``data``: the per-item table used (Dice, loss, raw signals).
    Every table carries ``model`` and ``run_id``; a run is identified by the
    pair (:func:`run_key`).
    * ``feasibility``: :func:`rgcal.calibration.certifiability_table` of the
      item table for every mode, ``alpha`` and ``delta`` under the start rule
      this run uses (calibration units per cell, ``n_min``, tolerable
      failures, ``n_start``, ``start_coverage``, ``certifiable``,
      ``reason``). A cell with ``certifiable = False`` is never certified by
      this run. It depends on the layout and the start rule only, so it can
      be fixed before any model is run; report per-group certificates only
      for cells pre-registered from it.
    """

    splits: pd.DataFrame
    summary: pd.DataFrame
    aurc: pd.DataFrame
    curves: pd.DataFrame
    shift: pd.DataFrame | None
    shift_summary: pd.DataFrame | None
    data: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    feasibility: pd.DataFrame | None = None
    weaker: pd.DataFrame | None = None
    weaker_summary: pd.DataFrame | None = None

    def save(self, out_dir: str | Path, *, figures: bool = False) -> list[Path]:
        """Write every table as CSV (plus ``config.json``) and, optionally, figures."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        written = []
        tables = {
            "splits": self.splits,
            "summary": self.summary,
            "aurc": self.aurc,
            "curves": self.curves,
            "data": self.data,
            "shift": self.shift,
            "shift_summary": self.shift_summary,
            "feasibility": self.feasibility,
            "weaker": self.weaker,
            "weaker_summary": self.weaker_summary,
        }
        for name, df in tables.items():
            if df is None:
                continue
            p = out / f"{name}.csv"
            df.to_csv(p, index=False)
            written.append(p)
        p = out / "config.json"
        p.write_text(json.dumps({**self.config, "notes": self.notes}, indent=2, default=str))
        written.append(p)
        if figures:
            written.extend(self.figures(out))
        return written

    def figures(self, out_dir: str | Path) -> list[Path]:
        """Save a risk-coverage figure per run and a split-summary figure per run,
        signal, alpha and delta (PNG). Runs are keyed on ``(model, run_id)``;
        file names are ``risk_coverage__<model>__<run_id>.png`` and
        ``splits__<model>__<run_id>__<signal>__a<alpha>_d<delta>.png``."""
        from .plots import plot_risk_coverage, plot_split_summary

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        written = []
        alphas = sorted(self.summary["alpha"].unique()) if len(self.summary) else []
        for (model, run_id), cur in self.curves.groupby(["model", "run_id"], sort=False):
            fig = plot_risk_coverage(cur, alpha=alphas[0] if alphas else None,
                                     title=f"{model}/{run_id}: risk-coverage (pooled)")
            p = out / f"risk_coverage__{_safe(model)}__{_safe(run_id)}.png"
            fig.savefig(p, dpi=150)
            written.append(p)
        keys = ["model", "run_id", "signal", "alpha", "delta"]
        for key, sub in self.summary.groupby(keys, sort=False):
            model, run_id, signal, a, d = key
            fig = plot_split_summary(sub, alpha=a, delta=d,
                                     title=f"{model}/{run_id} | {signal} | alpha={a:g}, delta={d:g}")
            p = out / f"splits__{_safe(model)}__{_safe(run_id)}__{_safe(signal)}__a{a:g}_d{d:g}.png"
            fig.savefig(p, dpi=150)
            written.append(p)
        return written


def _safe(x: Any) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(x))


def _as_list(x: Any) -> list[Any]:
    if isinstance(x, (str, Path)) or not isinstance(x, Sequence):
        return [x]
    return list(x)


# ------------------------------------------------------------------- analyze


def analyze(
    runs: Sequence[str | Path | Run] | str | Path | Run,
    items: pd.DataFrame | str | Path | None,
    scores: pd.DataFrame | str | Path,
    tau: float = 0.5,
    alpha: float | Sequence[float] = 0.1,
    delta: float | Sequence[float] = 0.1,
    signals: Sequence[str] | None = None,
    mode: str | Sequence[str] = ("item", "one_per_cluster"),
    groups: str | Sequence[str] = ("pooled", "mondrian"),
    R: int = 100,
    *,
    loss: LossKind = "binary",
    min_accept: int | None = None,
    min_accept_frac: float | None = None,
    grid: GridKind | Sequence[float] | np.ndarray = "calibration",
    start_mult: float = PLAN_START_MULT,
    split_rounding: Rounding = "random",
    empty_mask: EmptyMask = "abstain",
    cal_frac: float = 0.5,
    seed: int = PLAN_SEED,
    subset: str | None = None,
    group_col: str = "group6",
    cluster_col: str | None = "volume_group",
    rule_v: bool = True,
    multisample: bool = True,
    shift: bool = True,
    weaker: bool = True,
    crc_alphas: Sequence[float] = PLAN_CRC_ALPHAS,
    ca_level: float | None = PLAN_CA_LEVEL,
    n_boot: int = 500,
    orientation_overrides: Mapping[str, int] | None = None,
    out_dir: str | Path | None = None,
    figures: bool = False,
    **ltt_kwargs: Any,
) -> AnalysisResult:
    """Run the full selective-risk study.

    Parameters
    ----------
    runs
        Run directory/directories (``runs/<model>/<run_id>``) or loaded runs.
        Each ``(model, run_id)`` pair may occur once.
    items, scores
        Benchmark item table (``None``: the packaged table with rule V) and
        per-item greedy Dice, matched to runs on ``(model, run_id)`` (see
        module docstring).
    tau
        Dice threshold: the binary loss is ``1[Dice < tau]``.
    alpha, delta
        Target risk(s) and certificate failure probability(ies); lists are
        crossed.
    signals
        Signal names to compare (schema keys, ``mask_empty``, ``seg_emitted``,
        ``ms_*`` or ``x_*`` with ``orientation_overrides``). Default: every
        known signal that varies across items.
    mode
        ``"item"`` and/or ``"one_per_cluster"``.
    groups
        Calibration scheme(s): ``"pooled"``, ``"mondrian"``,
        ``"mondrian_bonferroni"``. Groups themselves are the group6 labels of
        the item table.
    R
        Number of random volume-disjoint calibration/test splits.
    loss
        ``"binary"`` (``1[Dice < tau]``, exact binomial p-values) or
        ``"continuous"`` (``1 - Dice``, Hoeffding-Bentkus p-values).
    grid, start_mult
        ``"calibration"`` (default; the analysis plan's pre-specified
        sensitivity analysis): data-dependent grid of calibration scores,
        ``start="first_testable"``, started by ``min_accept`` /
        ``min_accept_frac``; valid under the monotone selective-risk
        assumption (:mod:`rgcal.ltt`). ``"deployment"`` (the plan's primary,
        Sec. 10.3): in every split the fixed grid of
        :func:`rgcal.ltt.deployment_grid` from the deployment half's
        label-free scores (per cell for Mondrian), started at the first
        ``c_j = j / 100`` with ``c_j * n_cal >= start_mult * m0``, with
        ``start="top"`` and ``min_accept=1``; no monotonicity assumption. See
        :func:`rgcal.evaluate.evaluate_splits`. With the deployment grid,
        ``min_accept`` and ``min_accept_frac`` must stay ``None``. For the
        continuous loss its start (``1.5 m0`` by default) leaves the first
        test needing a mean loss near 0; raise ``start_mult`` if that is
        not intended. An array of thresholds is used as a fixed grid in every
        split (start and feasibility as for ``"calibration"``).
    split_rounding
        Calibration volumes per cell: ``"random"`` (randomised rounding,
        default) or ``"floor"`` (``floor(G_c / 2)`` as in the plan, Sec. 10.2,
        so the number of calibration volumes and ``j0`` are the same in every
        split).
    seed
        Split ``r`` uses ``default_rng(seed + r)`` and bootstrap replicate
        ``b`` ``default_rng(seed + 10_000 + b)`` (plan Sec. 5;
        :mod:`rgcal.seeds`). Default: the plan's 20261104.
    rule_v
        Apply the plan's rule V to the item table (default; see module
        docstring). ``False``: the table's own grouping.
    empty_mask
        ``"abstain"`` (default; the plan's deployed rule, Sec. 6.2 and 10.1):
        an item whose greedy output has no non-empty mask (``mask_empty`` true,
        or no sample-0 record) is a forced abstention. Its confidence becomes
        ``-inf`` for every signal, so it counts in coverage but is never
        answered by a finite threshold. The deployment grid's thresholds are
        always finite; the calibration grid's least selective threshold
        ``-inf`` answers every item and is certified only if the risk over
        all calibration items, these counted as failures, is ``<= alpha``.
        ``"answer"``: the plan's "always answer" sensitivity analysis; such
        items keep their signal value and their Dice (0).
    min_accept, min_accept_frac
        Calibration grid only. Where the fixed sequence starts: the first
        threshold accepting at least ``max(min_accept, ceil(min_accept_frac *
        n_cal), n_min)`` calibration units (items, or volumes in
        ``one_per_cluster`` mode; per group for Mondrian). **Certified
        coverage depends heavily on this choice**, and it must be fixed
        before looking at the losses; validity does not depend on it.
        Pre-registered defaults: ``min_accept_frac = None`` means 0.1;
        ``min_accept = None`` means 1 for the binary loss and, for the
        continuous loss, ``min_certifiable_n(alpha, level, alpha / 2, "hb")``
        with ``level = delta`` (``delta / G`` for ``"mondrian_bonferroni"``,
        ``G`` = number of groups in the item table): the smallest accepted
        set on which Hoeffding-Bentkus can certify an empirical risk of
        ``alpha / 2``; starting lower makes the first test need a mean loss
        of about 0, so nothing is certified. An explicit continuous-loss
        ``min_accept`` below that value triggers a warning. The effective
        values per ``(alpha, delta, scheme)`` are recorded in ``config``, and
        ``feasibility`` marks the cells whose calibration count is below the
        start (for example every Mondrian cell with fewer volumes than the
        continuous-loss start).
    shift
        Also run leave-one-group-out calibration (pooled, on the other groups;
        with the deployment grid, the grid comes from the held-out group;
        descriptive, see :func:`rgcal.evaluate.leave_one_group_out`).
    weaker, crc_alphas, ca_level
        Also run the guarantees with different semantics (plan Sec. 10.10):
        CRC joint risk at each level of ``crc_alphas`` (plan: 0.05, 0.10) and
        Conformal Alignment FDR at ``ca_level`` (plan: 0.20), with the
        binary loss ``1{Dice < tau}`` whatever ``loss`` is, on the splits and
        one-item-per-volume calibration units of the pooled
        ``one_per_cluster`` study (same ``seed``, ``R``, ``cal_frac`` and
        ``split_rounding``). ``ca_level=None`` skips Conformal Alignment and
        an empty ``crc_alphas`` skips CRC. Forced abstentions (``empty_mask``)
        are passed as such, so items whose signal is only missing keep
        Conformal Alignment's selection (:mod:`rgcal.weaker`). Results in
        ``weaker`` / ``weaker_summary``.
    out_dir, figures
        If ``out_dir`` is given, tables (and figures when ``figures``) are
        written there.
    ltt_kwargs
        Passed to :func:`rgcal.ltt.ltt_certify` (``procedure``, ``start``,
        ``start``; only ``procedure`` with the deployment grid). Pass a fixed
        grid as ``grid``.

    Notes
    -----
    ``mode="item"`` ignores clustering; its rows carry ``cluster_valid =
    False`` whenever a volume has several items and are only the naive
    comparison. Per-group (Mondrian) claims need ``mode="one_per_cluster"``.
    Groups with fewer calibration volumes than ``n_min`` are never certified
    by the binomial/HB tests used here; any valid test that is monotone in
    the losses certifies them with probability at most
    ``delta / (1 - alpha)^C`` (:mod:`rgcal.calibration`). The start rule can
    exclude more cells (``feasibility``).

    The plan's primary analysis (Sec. 10.3, 10.6) is::

        analyze(runs, None, scores, tau=0.5, alpha=0.2, delta=0.1,
                signals=["ms_greedy_mean_dice"], mode="one_per_cluster",
                groups=("pooled", "mondrian"), R=200, grid="deployment",
                split_rounding="floor", subset="clean_MedReasoner",
                seed=20261104)

    with S_agree = ``ms_greedy_mean_dice`` (mean Dice between the greedy
    mask and each sampled chain's mask; Sec. 11.1), rule V (``items=None``
    or any item table, ``rule_v=True``) and the plan's split seeds.
    ``summary`` then gives ``C-bar`` (``coverage_cw_mean`` of the pooled
    ``"ALL"`` row) and ``f+`` (``certified_frac``); ``weaker_summary`` gives
    the Sec. 10.10 box.
    """
    run_objs = [r if isinstance(r, Run) else load_run(r) for r in _as_list(runs)]
    keys = [run_key(r) for r in run_objs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise ValueError(f"runs passed more than once (model, run_id): {dup}")
    item_df = load_items(items, group_col=group_col, cluster_col=cluster_col, subset=subset, rule_v=rule_v)
    score_df = load_table(scores)
    alphas = [float(a) for a in _as_list(alpha)]
    deltas = [float(d) for d in _as_list(delta)]
    modes = [str(m) for m in _as_list(mode)]
    schemes = [str(g) for g in _as_list(groups)]
    if loss not in ("binary", "continuous"):
        raise ValueError("loss must be 'binary' or 'continuous'")
    pvalue = "binomial" if loss == "binary" else "hb"
    kind = grid_kind(grid)
    if empty_mask not in ("abstain", "answer"):
        raise ValueError(f"unknown empty_mask {empty_mask!r} (use 'abstain' or 'answer')")
    notes: list[str] = []
    n_groups = int(item_df["group"].nunique())
    if kind == "deployment":
        if min_accept is not None or min_accept_frac is not None:
            raise ValueError("grid='deployment' starts at j0 (start_mult) with min_accept=1; "
                             "leave min_accept and min_accept_frac at None")
        frac = 0.0
        starts = {(a, d, sch): 1 for a in alphas for d in deltas for sch in dict.fromkeys([*schemes, "pooled"])}
        start_kw: dict[str, Any] = {"start_mult": start_mult}
        if loss == "continuous":
            notes.append(f"grid='deployment' with loss='continuous': the fixed sequence starts at "
                         f"{start_mult:g} * n_min accepted units, where Hoeffding-Bentkus needs a mean loss near 0; "
                         "raise start_mult if a later start is intended")
    else:
        frac = DEFAULT_MIN_ACCEPT_FRAC if min_accept_frac is None else float(min_accept_frac)
        starts = _start_counts(loss, alphas, deltas, schemes, n_groups, min_accept, frac, notes)
        table_starts = {(a, d, sch): _start_count(loss, a, d / max(n_groups, 1) if sch == "mondrian_bonferroni"
                                                  else d, min_accept)
                        for a in alphas for d in deltas for sch in SCHEMES}
        start_kw = {"min_accept": table_starts, "min_accept_frac": frac}
    # Layout-only feasibility per mode under this run's start rule (also rejects an unknown mode before any
    # run is processed). A cell marked certifiable=False is never certified by this run.
    feasibility = pd.concat(
        [certifiability_table(item_df["group"], item_df["cluster"], alphas, deltas, cal_frac=cal_frac, mode=m,
                              **start_kw)
         for m in modes],  # type: ignore[arg-type]
        ignore_index=True,
    ) if modes else None
    if "item" in modes:
        sizes = item_df.groupby("cluster").size()
        if (sizes > 1).any():
            notes.append(
                f"mode='item' treats the {int(sizes[sizes > 1].sum())} items of {int((sizes > 1).sum())} "
                "multi-item volumes as independent: its certificates are not valid for clustered data "
                "(cluster_valid=False). Use it only as the naive comparison, never for per-group claims."
            )

    split_frames, shift_frames, aurc_frames, curve_frames, data_frames = [], [], [], [], []
    weaker_frames: list[pd.DataFrame] = []
    for run in run_objs:
        label = _label(run)
        dice = load_dice(score_df, run)
        table = build_table(run, item_df, dice, multisample=multisample, notes=notes)
        dice_v = table["dice"].to_numpy(dtype=float)
        if loss == "binary":
            loss_v = (dice_v < tau).astype(float)
        else:
            loss_v = np.clip(1.0 - dice_v, 0.0, 1.0)
        table["loss"] = loss_v
        sig_names = list(signals) if signals is not None else _default_signals(table, orientation_overrides)
        if not sig_names:
            notes.append(f"{label}: no usable signals")
        conf: dict[str, np.ndarray] = {}
        for name in sig_names:
            if name not in table:
                notes.append(f"{label}: signal {name!r} not available; skipped")
                continue
            n_nan = int(table[name].isna().sum())
            if n_nan:
                notes.append(f"{label}: signal {name!r} missing for {n_nan} item(s) (treated as least confident)")
        no_mask = _no_greedy_mask(table)
        table["forced_abstention"] = no_mask if empty_mask == "abstain" else False
        if empty_mask == "abstain" and no_mask.any():
            notes.append(f"{label}: {int(no_mask.sum())} item(s) without a non-empty greedy mask are "
                         "forced abstentions (confidence -inf for every signal)")
        for name in sig_names:
            if name in table:
                conf[name] = confidence_scores(table, name, orientation_overrides=orientation_overrides)
        data_frames.append(table)
        g = table["group"].to_numpy(dtype=object)
        cl = table["cluster"].to_numpy()
        ident = {"run_id": run.run_id, "model": run.model, "loss": loss, "tau": float(tau)}

        for name, c in conf.items():
            for a in alphas:
                for d in deltas:
                    for m in modes:
                        for sch in schemes:
                            df = evaluate_splits(c, loss_v, cl, g, alpha=a, delta=d, R=R, cal_frac=cal_frac,
                                                 mode=m, scheme=sch, seed=seed, pvalue=pvalue, grid=grid,
                                                 start_mult=start_mult, rounding=split_rounding,
                                                 **_start_args(kind, starts[(a, d, sch)], frac), **ltt_kwargs)
                            split_frames.append(df.assign(signal=name, **ident))
                        if shift and len(pd.unique(g)) > 1:
                            sdf = leave_one_group_out(c, loss_v, g, cl, alpha=a, delta=d, R=R, cal_frac=cal_frac,
                                                      mode=m, seed=seed, pvalue=pvalue, grid=grid,
                                                      start_mult=start_mult, rounding=split_rounding,
                                                      **_start_args(kind, starts[(a, d, "pooled")], frac),
                                                      **ltt_kwargs)
                            shift_frames.append(sdf.assign(signal=name, **ident))
            cur = risk_coverage_curve(c, loss_v)
            curve_frames.append(cur.assign(signal=name, **ident))
            if weaker:
                err = (dice_v < tau).astype(float)
                wk = evaluate_weaker_guarantees(c, err, cl, g, forced=table["forced_abstention"].to_numpy(dtype=bool),
                                                crc_alphas=crc_alphas, ca_level=ca_level, R=R, cal_frac=cal_frac,
                                                seed=seed, rounding=split_rounding)
                weaker_frames.append(wk.assign(signal=name, run_id=run.run_id, model=run.model, tau=float(tau)))

        if conf:
            aurc_frames.append(_aurc_table(conf, loss_v, g, cl, n_boot=n_boot, seed=seed).assign(**ident))

    def cat(frames: list[pd.DataFrame]) -> pd.DataFrame:
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    splits = _front(cat(split_frames), ["run_id", "model", "signal", "loss", "tau"])
    summary = summarize_splits(splits) if len(splits) else pd.DataFrame()
    shift_df = _front(cat(shift_frames), ["run_id", "model", "signal", "loss", "tau"]) if shift_frames else None
    shift_summary = summarize_splits(shift_df) if shift_df is not None and len(shift_df) else None
    weaker_df = _front(cat(weaker_frames), ["run_id", "model", "signal", "tau"]) if weaker_frames else None
    result = AnalysisResult(
        splits=splits,
        summary=summary,
        aurc=_front(cat(aurc_frames), ["run_id", "model", "loss", "tau"]),
        curves=_front(cat(curve_frames), ["run_id", "model", "signal", "loss", "tau"]),
        shift=shift_df,
        shift_summary=shift_summary,
        data=cat(data_frames),
        feasibility=feasibility,
        weaker=weaker_df,
        weaker_summary=summarize_weaker_guarantees(weaker_df) if weaker_df is not None and len(weaker_df) else None,
        notes=notes,
        config={
            "runs": [str(r.run_dir) for r in run_objs],
            "tau": tau,
            "alpha": alphas,
            "delta": deltas,
            "mode": modes,
            "groups": schemes,
            "R": R,
            "loss": loss,
            "pvalue": pvalue,
            "min_accept": "auto" if min_accept is None else int(min_accept),
            "min_accept_frac": float(frac),
            "grid": kind if kind != "fixed" else np.asarray(grid, dtype=float).tolist(),
            "start_mult": float(start_mult) if kind == "deployment" else None,
            "coverage_levels": "j/100, j=1..100" if kind == "deployment" else None,
            "split_rounding": split_rounding,
            "empty_mask": empty_mask,
            "min_accept_effective": {f"alpha={a:g},delta={d:g},scheme={sch}": v
                                     for (a, d, sch), v in starts.items()},
            "cal_frac": cal_frac,
            "seed": seed,
            "seed_scheme": "split r: default_rng(seed + r); bootstrap b: default_rng(seed + 10000 + b)",
            "subset": subset,
            "rule_v": bool(rule_v),
            "weaker": {"crc_alphas": [float(a) for a in crc_alphas],
                       "ca_level": None if ca_level is None else float(ca_level)} if weaker else None,
            "n_boot": n_boot,
            "ltt_kwargs": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ltt_kwargs.items()},
        },
    )
    if out_dir is not None:
        result.save(out_dir, figures=figures)
    return result


def _no_greedy_mask(table: pd.DataFrame) -> np.ndarray:
    """True for items whose greedy output has no non-empty mask: ``mask_empty``
    true, or unknown (no sample-0 record)."""
    if "mask_empty" not in table:
        return np.ones(len(table), dtype=bool)
    return table["mask_empty"].to_numpy(dtype=float) != 0.0


def _start_args(kind: str, min_accept: int, min_accept_frac: float) -> dict[str, Any]:
    """Start arguments for the LTT calls: none with the deployment grid (it
    fixes ``start="top"`` and ``min_accept=1`` itself)."""
    if kind == "deployment":
        return {}
    return {"min_accept": min_accept, "min_accept_frac": min_accept_frac}


def _start_count(loss: str, alpha: float, level: float, min_accept: int | None) -> int:
    """Effective ``min_accept`` at one test level (see :func:`analyze`): the
    explicit value, else 1 for the binary loss and the Hoeffding-Bentkus floor
    ``min_certifiable_n(alpha, level, alpha / 2, "hb")`` for the continuous one."""
    if min_accept is not None:
        return int(min_accept)
    if loss != "continuous":
        return 1
    return min_certifiable_n(alpha, level, alpha / 2.0, "hb")


def _start_counts(
    loss: str,
    alphas: Sequence[float],
    deltas: Sequence[float],
    schemes: Sequence[str],
    n_groups: int,
    min_accept: int | None,
    min_accept_frac: float,
    notes: list[str],
) -> dict[tuple[float, float, str], int]:
    """Effective ``min_accept`` per (alpha, delta, scheme); see :func:`analyze`.

    For the continuous loss the floor is computed at the level each
    certificate is tested at: ``delta``, or ``delta / n_groups`` for
    ``"mondrian_bonferroni"``. The leave-one-group-out study uses the
    ``"pooled"`` value."""
    if not (0.0 <= float(min_accept_frac) < 1.0):
        raise ValueError(f"min_accept_frac must lie in [0, 1), got {min_accept_frac!r}")
    if min_accept is not None and int(min_accept) < 1:
        raise ValueError("min_accept must be >= 1 (or None for the default)")
    out: dict[tuple[float, float, str], int] = {}
    for a in alphas:
        for d in deltas:
            for sch in dict.fromkeys([*schemes, "pooled"]):
                level = d / max(int(n_groups), 1) if sch == "mondrian_bonferroni" else d
                out[(a, d, sch)] = _start_count(loss, a, level, min_accept)
                if loss != "continuous":
                    continue
                floor = _start_count(loss, a, level, None)
                if min_accept is not None and int(min_accept) < floor:
                    msg = (
                        f"loss='continuous', alpha={a:g}, delta={d:g}, scheme={sch}: min_accept={int(min_accept)} "
                        f"is below {floor}, the smallest accepted set on which Hoeffding-Bentkus can certify an "
                        "empirical risk of alpha/2 at this level; the first test then needs a mean loss near 0 "
                        "and little or nothing will be certified"
                    )
                    warnings.warn(msg, UserWarning, stacklevel=3)
                    notes.append(msg)
    return out


def _front(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    first = [c for c in cols if c in df.columns]
    return df[first + [c for c in df.columns if c not in first]]


def _aurc_table(
    conf: Mapping[str, np.ndarray],
    loss: np.ndarray,
    groups: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """AURC per signal and group with paired cluster-bootstrap CIs.

    The reference signal for paired differences is the first signal."""
    names = list(conf)
    ref = names[0]
    mat = np.column_stack([conf[n] for n in names])
    rows = []
    for grp in ["ALL", *pd.unique(groups)]:
        m = np.ones(loss.size, dtype=bool) if grp == "ALL" else groups == grp
        if not m.any():
            continue
        sub, l_sub = mat[m], loss[m]

        def stat(s: np.ndarray, l: np.ndarray) -> np.ndarray:
            a = np.array([aurc(s[:, j], l) for j in range(s.shape[1])])
            return np.concatenate([a, a - a[0]])

        bs = cluster_bootstrap(stat, clusters[m], sub, l_sub, n_boot=n_boot, seed=seed)
        k = len(names)
        for j, name in enumerate(names):
            rows.append(
                {
                    "group": grp,
                    "signal": name,
                    "n": int(m.sum()),
                    "marginal_risk": float(l_sub.mean()),
                    "aurc": bs.estimate[j],
                    "aurc_ci_low": bs.lower[j],
                    "aurc_ci_high": bs.upper[j],
                    "excess_aurc": excess_aurc(sub[:, j], l_sub),
                    "ref_signal": ref,
                    "diff_vs_ref": bs.estimate[k + j],
                    "diff_ci_low": bs.lower[k + j],
                    "diff_ci_high": bs.upper[k + j],
                }
            )
    return pd.DataFrame(rows)
