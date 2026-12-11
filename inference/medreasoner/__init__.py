"""MedReasoner-{Soft,Hard}-7B adapter: vLLM reasoner + frozen MedSAM2, mirrored from upstream.

Upstream: PRIS-CV/MedReasoner @ 920fc2cf09f3620fcd33bdc62ba5db7d538b5662.

Modules (all import-light; torch/vLLM/sam2 are imported only inside the
functions that load a model):

* :mod:`.prompt`  - the upstream user-prompt template and Qwen2.5-VL chat rendering.
* :mod:`.parse`   - ``<answer>`` JSON extraction exactly as ``eval/utils.py``.
* :mod:`.engine`  - vLLM offline generation (greedy + K seeded chains) and a stub.
* :mod:`.medsam2` - MedSAM2 through ``SAM2ImagePredictor`` exactly as ``eval/statistic.py``.
* :mod:`.run`     - the CLI (``python -m inference.medreasoner.run``).
"""

UPSTREAM_REPO = "PRIS-CV/MedReasoner"
UPSTREAM_COMMIT = "920fc2cf09f3620fcd33bdc62ba5db7d538b5662"
