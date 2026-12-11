"""Decision tree of pillar 2 and the machine-readable decision record (plan Sec. 14.1).

The branch is determined once, on the original data, by the primary endpoint (Sec. 10.6): C-bar
and f+ of S_agree at (tau, alpha, delta) = (0.5, 0.20, 0.10), pooled ``clean_MedReasoner``:

* **A** (certifiable at useful coverage): C-bar >= 0.10 and f+ >= 0.50;
* **B** (certifiable, marginal): not A, and C-bar >= 0.02 and f+ >= 0.50;
* **C** (vacuous): otherwise.

Rule on other signals: the branch is decided by S_agree only. If S_agree is in B or C but another
H4 signal would be in A (its own C-bar and f+ at the primary), that signal's certificate is re-run
at ``delta / 5`` (Bonferroni over the five H4 signals) and the framing follows the branch of that
certificate (labelled as selected after seeing results). When several signals qualify, the one
with the largest C-bar is taken (``docs/amendments_pending/analysis.md``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .plan import BRANCH_A, BRANCH_B

__all__ = ["BRANCH_FRAMING", "branch", "framing_branch", "to_jsonable", "write_decisions"]

#: Framing per branch (Sec. 14.1).
BRANCH_FRAMING: dict[str, str] = {
    "A": "reliable grounding is achievable at X% coverage",
    "B": "certifiable, but only for a small fraction of queries",
    "C": "current medical reasoning grounders cannot be certified at clinically useful levels with the data "
         "available - here is what it would take",
}


def branch(c_bar: float, f_plus: float) -> str:
    """Branch of the decision tree from C-bar and f+ (Sec. 14.1)."""
    if not (np.isfinite(c_bar) and np.isfinite(f_plus)):
        return "C"
    if c_bar >= BRANCH_A[0] and f_plus >= BRANCH_A[1]:
        return "A"
    if c_bar >= BRANCH_B[0] and f_plus >= BRANCH_B[1]:
        return "B"
    return "C"


def framing_branch(primary: Mapping[str, float], others: Mapping[str, Mapping[str, float]],
                   rerun: Mapping[str, Mapping[str, float]] | None = None) -> dict[str, Any]:
    """The branch of S_agree and, per the rule on other signals, the framing branch.

    ``primary`` and every entry of ``others`` hold ``C_bar`` and ``f_plus`` at the primary delta;
    ``rerun`` holds the delta/5 re-run of the selected signal (``C_bar``, ``f_plus``). Returns
    ``branch`` (S_agree), ``other_signals_in_A``, ``selected_signal``, ``selected_branch_delta5``
    and ``framing_branch``.
    """
    b0 = branch(primary["C_bar"], primary["f_plus"])
    in_a = {s: v for s, v in others.items() if branch(v["C_bar"], v["f_plus"]) == "A"}
    out: dict[str, Any] = {"branch": b0, "framing": BRANCH_FRAMING[b0], "other_signals_in_A": sorted(in_a),
                           "selected_signal": None, "selected_branch_delta5": None, "framing_branch": b0}
    if b0 != "A" and in_a:
        sel = max(in_a, key=lambda s: in_a[s]["C_bar"])
        out["selected_signal"] = sel
        if rerun is not None and sel in rerun:
            b5 = branch(rerun[sel]["C_bar"], rerun[sel]["f_plus"])
            out["selected_branch_delta5"] = b5
            out["framing_branch"] = b5
            out["framing"] = BRANCH_FRAMING[b5] + f" (signal {sel}, delta/5 certificate, selected after seeing results)"
    return out


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas scalars and containers to JSON types (NaN -> null)."""
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if obj is None or isinstance(obj, (int, str)):
        return obj
    return str(obj)


def write_decisions(record: Mapping[str, Any], path: str | Path) -> Path:
    """Write the decision record as strict JSON (no NaN)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(to_jsonable(record), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return p
