"""The six calibration groups ("group6") used for Mondrian calibration.

U-MRG-14K has ten modalities, and OCT (17 test items), mammography (23),
dermoscopy (51) and fundus (84) are too small for per-modality selective
certificates (``min_calibration_n(0.1, 0.1) = 22`` *accepted* items). The paper
therefore pools them into six cells:

=========================  ===============================================
group6 label               modalities
=========================  ===============================================
``CT``                     CT
``MRI``                    MRI
``XR+MG``                  X-ray, digital mammography
``ENDO+DERM+FUNDUS+OCT``   endoscopy, dermoscopy, fundus photography, OCT
``PATH``                   pathology
``US``                     ultrasound
=========================  ===============================================
"""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["GROUP6", "MODALITY_TO_GROUP6", "group6", "group6_array"]

GROUP6: tuple[str, ...] = ("CT", "MRI", "XR+MG", "ENDO+DERM+FUNDUS+OCT", "PATH", "US")

MODALITY_TO_GROUP6: dict[str, str] = {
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

_ALIASES: dict[str, str] = {
    "ct": "CT",
    "mri": "MRI",
    "mr": "MRI",
    "xray": "XR+MG",
    "xr": "XR+MG",
    "cxr": "XR+MG",
    "digitalmammography": "XR+MG",
    "mammography": "XR+MG",
    "mg": "XR+MG",
    "endoscopy": "ENDO+DERM+FUNDUS+OCT",
    "dermoscopy": "ENDO+DERM+FUNDUS+OCT",
    "fundus": "ENDO+DERM+FUNDUS+OCT",
    "oct": "ENDO+DERM+FUNDUS+OCT",
    "pathology": "PATH",
    "histopathology": "PATH",
    "path": "PATH",
    "ultrasound": "US",
    "us": "US",
}
# group6 labels map to themselves.
_ALIASES.update({re.sub(r"[^a-z0-9]", "", g.lower()): g for g in GROUP6})


def group6(modality: str) -> str:
    """Map a U-MRG modality name (or a group6 label) to its group6 label.

    Matching ignores case, spaces and punctuation ("X-ray", "xray", "XR" all
    give ``"XR+MG"``). Raises ``KeyError`` for an unknown modality.
    """
    key = re.sub(r"[^a-z0-9]", "", str(modality).lower())
    try:
        return _ALIASES[key]
    except KeyError:
        raise KeyError(f"unknown modality {modality!r}; known: {sorted(MODALITY_TO_GROUP6)}") from None


def group6_array(modalities: ArrayLike) -> NDArray[np.object_]:
    """Vectorised :func:`group6`."""
    arr = np.asarray(modalities, dtype=object).reshape(-1)
    cache: dict[object, str] = {}
    out = np.empty(arr.size, dtype=object)
    for i, m in enumerate(arr):
        if m not in cache:
            cache[m] = group6(m)
        out[i] = cache[m]
    return out
