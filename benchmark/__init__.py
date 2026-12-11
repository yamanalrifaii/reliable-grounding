"""Corrected U-MRG-14K test benchmark (target-corrected, contamination-flagged).

Modules:

- :mod:`benchmark.items` -- ``items.jsonl`` loader, modality groups and flag names.
- :mod:`benchmark.gt` -- ground-truth masks and images read from the released parquet shards.
- :mod:`benchmark.build_items` -- regenerates ``items.jsonl`` and ``build_log.txt``.
- :mod:`benchmark.score` -- scores a cached prediction run (``python -m benchmark.score <run_dir>``).

See ``benchmark/README.md`` for what was corrected and how.
"""
