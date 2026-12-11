"""Paper figures (plan Sec. 15) as static PNGs (matplotlib, Agg backend).

* :func:`fig2_risk_coverage` - Fig. 2 in branch A: the risk-coverage curve of S_agree with the
  simultaneous bounds ``U_c`` (Sec. 10.7).
* :func:`fig2_frontier` - Fig. 2 in branches B and C: the certified-coverage frontier, mean
  ``U(tau, c)`` per tau (Sec. 10.8a), with ``U_c`` in a side panel (the plan's inset).
* :func:`fig3_cells` - Fig. 3: per-cell excess risk, pooled (H5) vs Mondrian vs LOCO (H6), with
  H6c as an extra panel (Sec. 11.3-11.4).

Colours: the first slots of the validated categorical palette (blue, orange, aqua, yellow), in a
fixed order per entity, with distinct markers and direct labels as secondary encoding (two slots
are below 3:1 contrast on white); every number is also in the CSV tables.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["SERIES_COLOURS", "fig2_risk_coverage", "fig2_frontier", "fig3_cells"]

SERIES_COLOURS: tuple[str, ...] = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
MARKERS: tuple[str, ...] = ("o", "s", "^", "D")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _style(ax: Any) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig2_risk_coverage(curve: pd.DataFrame, ucb: pd.DataFrame, path: str | Path, *, alpha: float,
                       signal: str = "S_agree") -> Path:
    """Risk-coverage curve (0/1 loss) of ``signal`` and the mean ``U_c`` with its 5-95% split range."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    cur = curve[(curve["signal"] == signal) & (curve["loss"] == "binary")]
    ax.plot(cur["coverage"], cur["risk"], color=SERIES_COLOURS[0], linewidth=2, label="empirical selective risk")
    u = ucb[ucb["signal"] == signal]
    ax.errorbar(u["coverage"], u["U_mean"], yerr=[u["U_mean"] - u["U_q05"], u["U_q95"] - u["U_mean"]], fmt="s",
                markersize=5, color=SERIES_COLOURS[1], ecolor=SERIES_COLOURS[1], elinewidth=1, capsize=2,
                label=r"$U_c$ (simultaneous, mean over splits)")
    ax.axhline(alpha, color=MUTED, linestyle="--", linewidth=1)
    ax.text(0.99, alpha, rf" $\alpha$ = {alpha:g}", color=MUTED, ha="right", va="bottom", transform=ax.get_yaxis_transform())
    ax.set_xlabel("coverage")
    ax.set_ylabel("P(Dice < 0.5 | answered)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"{signal}: risk-coverage with certified bounds", fontsize=9, color=INK)
    fig.tight_layout()
    p = Path(path)
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def _spread(values: list[float], gap: float) -> list[float]:
    """Label positions near ``values`` with at least ``gap`` between neighbours (order kept)."""
    order = np.argsort(values)
    pos = np.asarray(values, dtype=float)[order].copy()
    for i in range(1, pos.size):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    out = np.empty_like(pos)
    out[order] = pos
    return out.tolist()


def fig2_frontier(bounds: pd.DataFrame, ucb: pd.DataFrame, path: str | Path, *, signal: str = "S_agree",
                  alphas: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40)) -> Path:
    """Mean simultaneous bound ``U(tau, c)`` against ``c`` for each tau (direct labels at the right
    end), the alpha levels read off it as dashed guides, and ``U_c`` (tau = 0.5, ``1 - delta / 10``)
    in a side panel."""
    plt = _plt()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.6, 3.7), gridspec_kw={"width_ratios": [3, 1.25]})
    b = bounds[bounds["signal"] == signal]
    ends, names, cols = [], [], []
    for i, (tau, part) in enumerate(b.groupby("tau", sort=True)):
        col, mk = SERIES_COLOURS[i % 4], MARKERS[i % 4]
        part = part.sort_values("coverage")
        ax.plot(part["coverage"], part["U_mean"], color=col, marker=mk, markersize=4, linewidth=2,
                label=rf"$\tau$ = {tau:g}")
        ends.append(float(part["U_mean"].iloc[-1]))
        names.append(rf"$\tau$={tau:g}")
        cols.append(col)
    for y, name in zip(_spread(ends, 0.045), names):
        ax.text(1.02, y, name, color=INK, fontsize=8, va="center")
    for a in alphas:  # the alpha levels read off the frontier; their values are y ticks
        ax.axhline(a, color=MUTED, linestyle=":", linewidth=0.8, zorder=0)
    ax.set_xlim(0, 1.12)
    ax.set_ylim(0, 1)
    ax.set_yticks(sorted({0.0, *alphas, 0.6, 0.8, 1.0}))
    ax.set_xlabel("coverage c")
    ax.set_ylabel(r"$U(\tau, c)$: certified P(Dice < $\tau$ | answered)")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4)
    ax.set_title(f"Certified-coverage frontier ({signal}; 40 simultaneous bounds)", fontsize=9, color=INK)
    u = ucb[ucb["signal"] == signal].sort_values("coverage")
    if len(u):
        ax2.plot(u["coverage"], u["U_mean"], color=SERIES_COLOURS[0], linewidth=2, marker="o", markersize=4)
        ax2.set_title(r"$U_c$ ($\tau$ = 0.5, each at $\delta$/10)", fontsize=8, color=INK)
        ax2.set_ylim(0, 1)
        ax2.set_xlim(0, 1)
        ax2.set_xlabel("coverage c")
        _style(ax2)
    else:
        ax2.axis("off")
    fig.tight_layout()
    p = Path(path)
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def fig3_cells(h5: pd.DataFrame, h6: pd.DataFrame | None, h6c: Mapping[str, Any] | None, path: str | Path) -> Path:
    """Per-cell excess risk with 95% nested-bootstrap CIs: pooled threshold (H5), Mondrian
    (no CI) and LOCO (H6); second panel: H6c shift and within-target arms."""
    plt = _plt()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [3, 1.2]})
    cells = list(h5["cell"])
    y = np.arange(len(cells))
    series = [("pooled (H5)", h5["E"], h5.get("E_ci_low"), h5.get("E_ci_high"))]
    if "mondrian_E" in h5:
        series.append(("Mondrian", h5["mondrian_E"], None, None))
    if h6 is not None and len(h6):
        h6i = h6.set_index("cell").reindex(cells)
        series.append(("LOCO (H6)", h6i["E_loco"], h6i["E_ci_low"], h6i["E_ci_high"]))
    off = np.linspace(-0.22, 0.22, len(series))
    for i, (name, est, lo, hi) in enumerate(series):
        est = np.asarray(est, dtype=float)
        xerr = None
        if lo is not None and hi is not None:
            xerr = [est - np.asarray(lo, dtype=float), np.asarray(hi, dtype=float) - est]
            xerr = [np.where(np.isfinite(v), np.maximum(v, 0), 0) for v in xerr]
        ax.errorbar(est, y + off[i], xerr=xerr, fmt=MARKERS[i], color=SERIES_COLOURS[i], ecolor=SERIES_COLOURS[i],
                    markersize=5, elinewidth=1, capsize=2, label=name)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(cells)
    ax.invert_yaxis()
    ax.set_xlabel("excess risk E (realised - reference)")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.set_title("Per-cell excess risk", fontsize=9, color=INK)
    if h6c:
        vals = [("shift", h6c.get("E_shift"), h6c.get("E_shift_ci")), ("within", h6c.get("E_within"), None)]
        for i, (name, v, ci) in enumerate(vals):
            if v is None or not np.isfinite(v):
                continue
            xerr = None if not ci else [[max(v - ci[0], 0)], [max(ci[1] - v, 0)]]
            ax2.errorbar([v], [i], xerr=xerr, fmt=MARKERS[i], color=SERIES_COLOURS[i], markersize=5, capsize=2)
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(["6K -> compl.", "within compl."])
        ax2.invert_yaxis()
        ax2.axvline(0, color=MUTED, linewidth=1)
        _style(ax2)
        ax2.set_title("H6c", fontsize=9, color=INK)
        ax2.set_xlabel("E")
    else:
        ax2.axis("off")
    fig.tight_layout()
    p = Path(path)
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p
