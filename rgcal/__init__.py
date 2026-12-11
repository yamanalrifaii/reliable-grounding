"""rgcal: finite-sample selective-risk calibration (Learn-then-Test) for
language-driven medical grounding.

Main guarantee (Learn-then-Test, fixed-sequence testing): with probability at
least ``1 - delta`` over the calibration draw,

    P(Dice < tau | query answered) <= alpha

for an exchangeable test query, where a query is answered when its confidence
``s >= lam_hat``. The guarantee is distribution-free in the score and loss
distributions, under two stated conditions. (i) Calibration and test units are
exchangeable: items, or volumes with ``mode="one_per_cluster"`` for clustered
data. (ii) For the default procedure (data-dependent grid,
``start="first_testable"``), the selective risk ``R(lam)`` is non-increasing in
the threshold (the monotone selective-risk assumption). A fixed grid with
``start="top"`` or ``procedure="bonferroni"`` drops (ii). See :mod:`rgcal.ltt`
for the exact conditions and for the two baselines with different semantics
(CRC joint risk, Conformal-Alignment FDR).

The analysis plan's primary certificate (Sec. 10.3) uses such a fixed grid:
the deployment half's volume-weighted score quantiles at ``c_j = j / 100``
(:func:`deployment_grid`), started at ``j0`` (:func:`start_index`), with
``start="top"``. ``evaluate_splits(..., grid="deployment")``,
``analyze(..., grid="deployment")`` and ``python -m rgcal analyze --grid
deployment`` build it in every split; the default configuration is the
plan's sensitivity analysis.

Plan conventions applied by default: split ``r`` uses
``default_rng(20261104 + r)`` and bootstrap replicate ``b``
``default_rng(20261104 + 10_000 + b)`` (Sec. 5, :mod:`rgcal.seeds`); item
tables get rule V (video-level groups, Sec. 2.3,
:func:`benchmark.items.apply_rule_v`); score rows are matched to runs on
``(model, run_id)``.

Modules
-------
pvalues      binomial and Hoeffding-Bentkus p-values, ``min_calibration_n``
ltt          LTT certificates, the pre-registered deployment grid and start,
             CRC joint-risk baseline, conformal alignment
seeds        the plan's split and bootstrap seeds (Sec. 5)
clusters     one-item-per-cluster sampling, volume-disjoint splits
calibration  pooled and Mondrian (per-group) calibration, per-group reports,
             ``certifiability_table`` (what each cell can certify at all)
evaluate     repeated splits, risk-coverage, AURC, cluster bootstrap, shift
weaker       CRC joint risk and Conformal Alignment FDR per split (Sec. 10.10)
shift        H6c (U-MRG-6K super-category shift) and H6 per cell, exact design
groups       group6 calibration cells
predictions  cached-prediction loader and ``validate_run``
signals      signal orientation and multi-sample mask-agreement signals
analysis     ``analyze()``: end-to-end tidy results (CLI: ``python -m rgcal``)
plots        optional matplotlib figures
"""

from .analysis import AnalysisResult, analyze, build_table, confidence_scores, load_dice, load_items, run_key
from .calibration import (
    MondrianResult,
    calibrate,
    certifiability_table,
    max_errors_at_full_coverage,
    mondrian_calibrate,
    per_group_report,
    pooled_calibrate,
)
from .clusters import cluster_split, cluster_weights, one_per_cluster
from .evaluate import (
    BootstrapResult,
    aurc,
    cluster_bootstrap,
    cross_group_shift,
    evaluate_splits,
    excess_aurc,
    leave_one_group_out,
    risk_coverage_curve,
    selective_risk,
    summarize_splits,
)
from .groups import GROUP6, MODALITY_TO_GROUP6, group6, group6_array
from .ltt import (
    COVERAGE_LEVELS,
    PLAN_START_MULT,
    JointRiskCertificate,
    SelectiveCertificate,
    acceptance_counts,
    apply_threshold,
    conformal_alignment_select,
    coverage_grid,
    crc_joint_threshold,
    deployment_grid,
    ltt_certify,
    ltt_selective_threshold,
    ltt_selective_threshold_hb,
    start_index,
)
from .predictions import Run, load_run, safe_item_id, safe_item_ids, signals_frame, validate_run
from .seeds import BOOTSTRAP_OFFSET, PLAN_SEED, bootstrap_rng, bootstrap_seed, split_rng, split_seed
from .shift import (
    H6C_SUBSET,
    h6c_from_table,
    h6c_population,
    h6c_sizes,
    h6c_splits,
    score_shift_ks,
    shift_splits,
    summarize_shift_splits,
)
from .weaker import (
    PLAN_CA_LEVEL,
    PLAN_CRC_ALPHAS,
    evaluate_weaker_guarantees,
    summarize_weaker_guarantees,
)
from .pvalues import (
    bentkus_pvalue,
    binomial_pvalue,
    clopper_pearson_upper,
    hb_pvalue,
    hoeffding_pvalue,
    min_calibration_n,
    min_certifiable_n,
)
from .signals import (
    SIGNAL_ORIENTATION,
    compute_multisample_signals,
    dice,
    majority_mask,
    mean_pairwise_dice,
    multisample_signals,
    orientation,
    to_confidence,
)

__all__ = [
    "AnalysisResult",
    "BOOTSTRAP_OFFSET",
    "BootstrapResult",
    "COVERAGE_LEVELS",
    "H6C_SUBSET",
    "PLAN_CA_LEVEL",
    "PLAN_CRC_ALPHAS",
    "PLAN_SEED",
    "GROUP6",
    "JointRiskCertificate",
    "MODALITY_TO_GROUP6",
    "MondrianResult",
    "PLAN_START_MULT",
    "Run",
    "SIGNAL_ORIENTATION",
    "SelectiveCertificate",
    "acceptance_counts",
    "analyze",
    "apply_threshold",
    "aurc",
    "bentkus_pvalue",
    "binomial_pvalue",
    "bootstrap_rng",
    "bootstrap_seed",
    "build_table",
    "calibrate",
    "certifiability_table",
    "clopper_pearson_upper",
    "cluster_bootstrap",
    "cluster_split",
    "cluster_weights",
    "compute_multisample_signals",
    "confidence_scores",
    "conformal_alignment_select",
    "coverage_grid",
    "crc_joint_threshold",
    "deployment_grid",
    "cross_group_shift",
    "dice",
    "evaluate_splits",
    "evaluate_weaker_guarantees",
    "excess_aurc",
    "group6",
    "group6_array",
    "h6c_from_table",
    "h6c_population",
    "h6c_sizes",
    "h6c_splits",
    "hb_pvalue",
    "hoeffding_pvalue",
    "leave_one_group_out",
    "load_dice",
    "load_items",
    "load_run",
    "ltt_certify",
    "ltt_selective_threshold",
    "ltt_selective_threshold_hb",
    "majority_mask",
    "max_errors_at_full_coverage",
    "mean_pairwise_dice",
    "min_calibration_n",
    "min_certifiable_n",
    "mondrian_calibrate",
    "multisample_signals",
    "one_per_cluster",
    "orientation",
    "per_group_report",
    "pooled_calibrate",
    "risk_coverage_curve",
    "run_key",
    "safe_item_id",
    "safe_item_ids",
    "score_shift_ks",
    "selective_risk",
    "shift_splits",
    "signals_frame",
    "split_rng",
    "split_seed",
    "start_index",
    "summarize_shift_splits",
    "summarize_splits",
    "summarize_weaker_guarantees",
    "to_confidence",
    "validate_run",
]

__version__ = "0.1.0"
