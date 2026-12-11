"""MedSAM2 given a box drawn from the ground-truth mask (oracle reference for the reasoner -> MedSAM2 pipeline).

Uses the exact MedSAM2 build and ``predict`` call of MedReasoner's
``eval/statistic.py`` (:mod:`inference.medreasoner.medsam2`), with the
reasoner's prompt replaced by the GT mask's tight box (``gt_box_from_mask``;
``--box-source gt_box`` uses the corrected target box), so the gap between
this run and MedReasoner isolates the reasoning error from the segmenter error.
"""
