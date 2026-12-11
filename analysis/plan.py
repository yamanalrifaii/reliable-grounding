"""Pre-registered constants of the analysis plan (``docs/analysis_plan.md`` v1.0, frozen).

Every number here is quoted from the plan; the section is given next to it. Nothing in this
module is tuned on data. Functions elsewhere in :mod:`analysis` take these as defaults and
record the values they used in their outputs.
"""

from __future__ import annotations

import math

from rgcal.seeds import PLAN_SEED

__all__ = [
    "PLAN_SEED",
    "TAU",
    "ALPHA",
    "DELTA",
    "START_MULT",
    "SMALL_CELL_MULT",
    "C10",
    "UCB_BONFERRONI",
    "FRONTIER_TAUS",
    "FRONTIER_ALPHAS",
    "FRONTIER_BONFERRONI",
    "FIXED_COVERAGE",
    "H3_FALLBACK_ALPHAS",
    "H3_MIN_COVERAGE",
    "H3_VALID",
    "H3_VIOLATED",
    "H3B_SE_MULT",
    "BRANCH_A",
    "BRANCH_B",
    "H4_DEGENERATE",
    "FWER",
    "R_SPLITS",
    "B_OUTER",
    "R_INNER",
    "B_BOOT",
    "B_H3B",
    "CI_LEVEL",
    "SECONDARY_TAUS",
    "SECONDARY_ALPHAS",
    "SECONDARY_DELTAS",
    "PRIMARY_SUBSET",
    "SECONDARY_SUBSET",
    "LEAKY_SUBSET",
    "RANKING_SUBSET",
    "W2_SIZES",
    "UNANIMOUS_MIN_DICE",
    "H1_MIN_LOG_FACTOR",
    "H1_LEARNED_BETA",
    "H1_LEARNED_LB",
    "H1_NOT_LEARNED_UB",
    "H2_GAP_FLOOR",
    "H2_GAP_FRACTION",
    "H7_AUROC_LB",
    "IMAGE_SIZE",
    "H6B_CELLS",
    "H6_SECONDARY_SOURCE",
    "CRC_ALPHAS",
    "CA_LEVEL",
]

#: Primary (tau, alpha, delta) (Sec. 0, 10.5).
TAU: float = 0.5
ALPHA: float = 0.20
DELTA: float = 0.10
#: Start multiplier of the fixed sequence: ``j0`` is the first ``c_j`` with ``c_j n_cal >= 1.5 m0`` (Sec. 10.3).
START_MULT: float = 1.5
#: Sec. 12 hierarchical fallback: cells with ``n_cal < 3 m0`` (33 at the primary) cannot certify
#: even 50% coverage and are merged into one small-cell pool.
SMALL_CELL_MULT: float = 3.0

#: Fixed coverages of the key secondary endpoint (Sec. 10.7) and of the frontier (Sec. 10.8a).
C10: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00)
#: ``U_c`` holds at confidence ``1 - delta / 10`` (Bonferroni over the 10 levels; Sec. 10.7).
UCB_BONFERRONI: int = 10
#: Frontier thresholds and the alpha values read off it (Sec. 10.8a).
FRONTIER_TAUS: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7)
FRONTIER_ALPHAS: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40)
#: ``U(tau, c)`` holds at confidence ``1 - delta / 40`` (Bonferroni over 4 x 10 bounds; Sec. 10.8a).
FRONTIER_BONFERRONI: int = 40
#: Fixed coverage of the operating-point fallback (Sec. 11.3, 11.4) and of H6b (Sec. 11.4).
FIXED_COVERAGE: float = 0.20

#: H3 operating point: the primary alpha if C-bar >= 0.05, else the smallest of these (Sec. 10.9).
H3_FALLBACK_ALPHAS: tuple[float, ...] = (0.25, 0.30)
H3_MIN_COVERAGE: float = 0.05
#: H3 decision thresholds on the violation frequency v-hat (Sec. 10.9; ``validity_summary.md`` Table I).
H3_VALID: float = 0.180
H3_VIOLATED: float = 0.215
#: H3b software check: violation rate <= delta + 3 SE_MC (Sec. 10.9).
H3B_SE_MULT: float = 3.0

#: Decision tree (Sec. 14.1): (minimum C-bar, minimum f+) of branches A and B.
BRANCH_A: tuple[float, float] = (0.10, 0.50)
BRANCH_B: tuple[float, float] = (0.02, 0.50)
#: H4 degenerate case: every signal of the family below this C-bar (Sec. 11.2).
H4_DEGENERATE: float = 0.02
#: Family-wise error rate of every Holm family and level of the single one-sided tests (Sec. 11, 13).
FWER: float = 0.05

#: Splits and bootstrap sizes (Sec. 10.2, 13, 10.9).
R_SPLITS: int = 200
B_OUTER: int = 500
R_INNER: int = 50
B_BOOT: int = 2000
B_H3B: int = 1000
CI_LEVEL: float = 0.95

#: Secondary grid (Sec. 10.8).
SECONDARY_TAUS: tuple[float, ...] = (0.3, 0.5, 0.7)
SECONDARY_ALPHAS: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)
SECONDARY_DELTAS: tuple[float, ...] = (0.05, 0.10)

#: Populations (Sec. 2.4, 10.2, 10.11, 9.2).
PRIMARY_SUBSET: str = "clean_MedReasoner"
SECONDARY_SUBSET: str = "MedReasoner_trainvol_removed"
LEAKY_SUBSET: str = "full"
RANKING_SUBSET: str = "clean_shared_strict"

#: "What it would take" W2 calibration sizes (Sec. 14.3).
W2_SIZES: tuple[int, ...] = (299, 600, 1000, 2000, 5000)
#: Unanimously wrong: all K sampled masks agree at min pairwise Dice >= 0.8 (Sec. 11.6).
UNANIMOUS_MIN_DICE: float = 0.8

#: H1 (Sec. 9.1): axes with |ln f| >= ln 1.05 enter; decision thresholds on beta-hat.
H1_MIN_LOG_FACTOR: float = math.log(1.05)
H1_LEARNED_BETA: float = 0.5
H1_LEARNED_LB: float = 0.25
H1_NOT_LEARNED_UB: float = 0.25
#: H2 (Sec. 9.2) rule (b): |delta lead| >= max(0.5 |lead_full|, 2.0 Dice points).
H2_GAP_FLOOR: float = 2.0
H2_GAP_FRACTION: float = 0.5
#: H7 (Sec. 11.5): MedReasoner's AUROC CI lower bound must exceed 0.60.
H7_AUROC_LB: float = 0.60

#: U-MRG test images are 840 x 840 (Sec. 2.1); H1 secondary (i) flags coordinates beyond it.
IMAGE_SIZE: int = 840
#: H6b population cells (Sec. 11.4) and the H6 secondary source cells.
H6B_CELLS: tuple[str, ...] = ("CT", "MRI")
H6_SECONDARY_SOURCE: tuple[str, ...] = ("CT", "MRI")
#: Guarantees with other semantics (Sec. 10.10).
CRC_ALPHAS: tuple[float, ...] = (0.05, 0.10)
CA_LEVEL: float = 0.20
