"""Optional matplotlib figures (object-oriented API; no pyplot state, no GUI).

Colours follow a validated colour-blind-safe categorical order (blue, orange,
aqua, yellow, magenta, green, violet, red), assigned in fixed order and never
cycled. Signals beyond the eighth are drawn in neutral grey as "other".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

__all__ = ["PALETTE", "plot_risk_coverage", "plot_split_summary"]

PALETTE: tuple[str, ...] = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
)
_SURFACE = "#fcfcfb"
_INK = "#0b0b0b"
_INK_2 = "#52514e"
_GRID = "#e4e3df"
_OTHER = "#b5b4ae"


def _style(ax) -> None:  # type: ignore[no-untyped-def]
    ax.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_INK_2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=_INK_2, labelsize=8, width=0.6)
    ax.grid(True, color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_risk_coverage(
    curves: pd.DataFrame,
    *,
    alpha: float | None = None,
    title: str | None = None,
) -> Figure:
    """Risk-coverage curves, one line per signal.

    ``curves`` needs columns ``signal, coverage, risk`` (as produced by
    :func:`rgcal.evaluate.risk_coverage_curve` with a ``signal`` column). A
    dashed line marks ``alpha``.
    """
    fig = Figure(figsize=(8.4, 4.2), facecolor=_SURFACE, layout="constrained")
    ax = fig.add_subplot()
    _style(ax)
    for i, (name, cur) in enumerate(curves.groupby("signal", sort=False)):
        cur = cur.sort_values("coverage")
        colour = PALETTE[i] if i < len(PALETTE) else _OTHER
        label = str(name) if i < len(PALETTE) else ("other signals" if i == len(PALETTE) else None)
        ax.step(cur["coverage"], cur["risk"], where="post", color=colour, linewidth=1.5, label=label)
    if alpha is not None:
        ax.axhline(alpha, color=_INK_2, linewidth=0.9, linestyle=(0, (4, 3)))
        ax.annotate(f"alpha = {alpha:g}", xy=(1.0, alpha), xycoords=("axes fraction", "data"),
                    xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom",
                    color=_INK_2, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Coverage (fraction answered)", color=_INK, fontsize=9)
    ax.set_ylabel("Selective risk among answered", color=_INK, fontsize=9)
    if title:
        ax.set_title(title, color=_INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=_INK, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return fig


def plot_split_summary(
    summary: pd.DataFrame,
    *,
    alpha: float,
    delta: float,
    title: str | None = None,
) -> Figure:
    """Two panels per group: mean certified coverage (bars = 5-95% over
    splits) and the realised test-half violation frequency. One series per
    scheme x mode. Expects :func:`rgcal.evaluate.summarize_splits` output.

    For ``one_per_cluster`` rows the right panel shows ``violation_freq_cw``
    (volume-weighted, the law their guarantee refers to), for ``item`` rows
    ``violation_freq``. No ``delta`` reference line is drawn: the splits are
    re-splits of one dataset with test-half noise, so this frequency is not an
    estimate of the probability that ``delta`` bounds (see
    :mod:`rgcal.evaluate`). ``delta`` only appears in the footnote.
    """
    df = summary.copy()
    df["series"] = df["scheme"].astype(str) + " / " + df["mode"].astype(str)
    df["violation_plot"] = df["violation_freq"]
    if "violation_freq_cw" in df:
        cw = df["mode"].astype(str) == "one_per_cluster"
        df.loc[cw, "violation_plot"] = df.loc[cw, "violation_freq_cw"]
    groups = list(pd.unique(df["group"]))
    series = list(pd.unique(df["series"]))
    fig = Figure(figsize=(9.0, 0.45 * len(groups) + 2.0), facecolor=_SURFACE, layout="constrained")
    ax_cov, ax_vio = fig.subplots(1, 2, sharey=True)
    for ax in (ax_cov, ax_vio):
        _style(ax)
    y = np.arange(len(groups))
    width = 0.7 / max(len(series), 1)
    for i, s in enumerate(series):
        colour = PALETTE[i] if i < len(PALETTE) else _OTHER
        sub = df[df["series"] == s].set_index("group").reindex(groups)
        off = (i - (len(series) - 1) / 2) * width
        ax_cov.errorbar(sub["coverage_mean"], y + off,
                        xerr=[sub["coverage_mean"] - sub["coverage_q05"], sub["coverage_q95"] - sub["coverage_mean"]],
                        fmt="o", color=colour, markersize=5, elinewidth=0.9, capsize=0, label=s)
        ax_vio.plot(sub["violation_plot"], y + off, "o", color=colour, markersize=5, label=s)
    ax_cov.set_yticks(y, groups)
    ax_cov.invert_yaxis()
    ax_cov.set_xlim(0, 1)
    ax_vio.set_xlim(0, 1)
    ax_cov.set_xlabel("Certified coverage on test half (mean, 5-95%)", color=_INK, fontsize=9)
    ax_vio.set_xlabel(
        f"Realised test-half violation frequency (risk > {alpha:g})\n"
        f"volume-weighted for one_per_cluster; not comparable with delta = {delta:g}",
        color=_INK, fontsize=9,
    )
    handles, labels = ax_cov.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(series), 4),
               frameon=False, fontsize=8, labelcolor=_INK)
    if title:
        fig.suptitle(title, color=_INK, fontsize=10, x=0.01, ha="left")
    return fig
