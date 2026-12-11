"""analysis: every pre-registered analysis of ``docs/analysis_plan.md`` v1.0 that rgcal does not
already provide, and the single entry point that produces the paper's tables and figures.

Built on :mod:`rgcal` (certificates, splits, seeds, shift designs, CRC / Conformal Alignment) and
:mod:`benchmark` (item table with rule V, metrics). Plan sections are cited as ``Sec. n``.

Modules
-------
plan        the plan's constants (tau, alpha, delta, C10, frontier, H3 thresholds, B, R, ...)
stats       Holm, Bonferroni, bootstrap p-values and intervals, volume resampling with copies, AUROC
engine      split engine: the primary split study with U_c (Sec. 10.7), the frontier (Sec. 10.8a)
            and Mondrian for several signals at once, the shift design (Sec. 11.4), the nested
            volume bootstrap (Sec. 13); reproduces rgcal's ``evaluate_splits`` / ``shift_splits``
signals     S_conf, S_pace (reader of the ``rg-coord-tokens/1`` side files), S_sdc (saved MedSAM2
            logits), S_ent, S_iou, S_agree; the per-run signal table (Sec. 11.1)
data        runs, scores and roles; the per-item tables of pillars 2-3
pillar1     Table 1, Table 2, H1, H2 (+ sensitivity), oracle gap, colour (Sec. 9)
pillar2     primary endpoint, key secondary, frontier, H3, H3b, other semantics, sensitivity
            analyses, secondary grid, signal quality (Sec. 10)
pillar3     H4, H5, H6, H6b, H6c, H7, unanimously wrong (Sec. 11); small-cell pool (Sec. 12)
whatif      "what it would take" W1-W4 (Sec. 14.3)
decisions   decision tree and the rule on other signals (Sec. 14.1); ``decisions.json``
figures     Fig. 2 (risk-coverage / frontier) and Fig. 3 (per-cell excess risk)
synthetic   schema-format synthetic runs with side files, for testing blind (Sec. 13)
run_all     ``python -m analysis.run_all --runs <dirs> --out <dir>``

Open interpretation points are listed in ``docs/amendments_pending/analysis.md``; the code follows
the plan as written and makes the choices listed there.
"""

from .decisions import branch, framing_branch
from .engine import nested_bootstrap, pooled_statistics, pooled_study, shift_statistics, shift_study
from .plan import ALPHA, C10, DELTA, FRONTIER_TAUS, PLAN_SEED, TAU
from .signals import H4_FAMILY, PLAN_SIGNALS, PRIMARY_SIGNAL, pace_from_tokens, plan_signal_table, s_conf, sdc_from_logits
from .stats import auroc, bootstrap_pvalue, holm, percentile_ci, resample_volumes

__all__ = [
    "ALPHA",
    "C10",
    "DELTA",
    "FRONTIER_TAUS",
    "H4_FAMILY",
    "PLAN_SEED",
    "PLAN_SIGNALS",
    "PRIMARY_SIGNAL",
    "TAU",
    "auroc",
    "bootstrap_pvalue",
    "branch",
    "framing_branch",
    "holm",
    "nested_bootstrap",
    "pace_from_tokens",
    "percentile_ci",
    "plan_signal_table",
    "pooled_statistics",
    "pooled_study",
    "resample_volumes",
    "s_conf",
    "sdc_from_logits",
    "shift_statistics",
    "shift_study",
]

__version__ = "0.1.0"
