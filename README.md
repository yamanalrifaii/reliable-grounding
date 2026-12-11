# reliable-grounding

Code, pre-registration record, benchmark corrections and results for the paper
**"Can a Reasoning-Based Medical Grounder Be Certified? A Pre-registered Audit and Risk-Control Study"**
(under review).

We ask whether a reasoning-based medical grounder, MedReasoner, can be certified to keep failed masks
(Dice < 0.5) to at most 20% of answered queries with 90% confidence, under an analysis plan frozen before any
model output. Along the way we audit its benchmark, U-MRG-14K, and find mis-scaled box and point targets,
train-test leakage and greyscale-only images. Four models were run on the benchmark: MedReasoner-Soft (the
main model), MedReasoner-Hard, MedPLIB, and MedSAM2 given the true box as a reference. Certification with
Learn-then-Test is valid but vacuous for both MedReasoner variants, and MedPLIB certifies nothing with its own
quality score; the same procedure certifies the oracle, a degraded oracle and a synthetic signal
of AUROC 0.9, so the bottleneck is the models' error signal, not the procedure.

## What is here

| Path | Contents |
|---|---|
| `docs/analysis_plan.md` | The pre-registered analysis plan, with Amendments 1-3 in §16 |
| `docs/power/` | Power analysis scripts and outputs; `outputs/prereg_sha256.txt` is the hash manifest of the frozen plan, code and inputs |
| `docs/amendments_pending/`, `docs/checks/` | Code-level resolutions of ambiguities in the plan; audit and data-check notes |
| `release/umrg14k-corrections/` | Corrected box and point targets and leakage / clean-subset flags for the U-MRG-14K test split (CC BY-NC-SA 4.0; see its README) |
| `benchmark/` | Item table (questions removed, see below), target correction, scorer |
| `inference/` | Model adapters: MedReasoner-Soft and -Hard, MedPLIB, the MedSAM2 box oracle, and others |
| `schema/` | The cached-prediction format (`predictions.md`) that every model run follows |
| `rgcal/`, `analysis/` | The certification library and the pre-registered analysis (`python -m analysis.run_all`) |
| `results/` | Outputs of the analysis (`decisions.json`, tables, figures) for the confirmatory MedReasoner-Soft run and the four-model run, MedPLIB H2 sensitivity runs, and per-item score tables for every model run |

## Setup

```sh
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Model inference needs separate environments and a GPU; see `inference/*/README.md`.

## Getting the benchmark data and restoring the questions

```sh
huggingface-cli download zzzyzh/U_MRG_14k --repo-type dataset \
    --revision c09466bec193fc4600d1cfacde3e15918ba7e2a4 \
    --include "data/test-*.parquet" --local-dir data/umrg14k_hf
python -m benchmark.restore_questions --parquet-dir data/umrg14k_hf/data
```

The restore writes `benchmark/items.jsonl` exactly as it was built, and checks its SHA-256 against the
pre-registration manifest. Point `UMRG_PARQUET_DIR` at the same directory for the scorer and the release build.
Do not commit the restored file.

## Verifying the pre-registration

`docs/power/outputs/prereg_sha256.txt` lists the SHA-256 of the plan, the analysis code and the inputs at
the freeze; later changes are recorded in the same file with the superseded hashes. To check the files in
this repository:

```sh
grep -E '^[0-9a-f]{64}  ' docs/power/outputs/prereg_sha256.txt | grep -v '/Users/' | shasum -a 256 -c
```

Everything verifies except `benchmark/items.jsonl` until the questions are restored (above). Four entries
point to the authors' private audit notes (`umrg_test_item_flags.csv`, `umrg_bug_and_contamination.md`,
`baselines_compute.md`, `novelty.md`), which are not released; their hashes are kept as recorded. For the
same reason, three hash-locked files (the manifest, `benchmark/README.md`, `docs/references.bib`) still
contain local absolute paths: editing them would break their hashes.

## Reproducing the results

- **Analysis** (CPU): `python -m analysis.run_all --runs <run directories> --out <dir>` produces
  `decisions.json`, the tables and the figures in `results/`. It reads the model run directories, which are
  produced by inference (see `inference/*/README.md`) and are not redistributed.
- **Scores**: `python -m benchmark.score <run directory>` writes the per-item scores in
  `results/per_item_scores/`.

## Licence

- Code: MIT (`LICENSE`).
- Corrected targets and derived tables in `release/umrg14k-corrections/`: CC BY-NC-SA 4.0 (`release/umrg14k-corrections/LICENSE`).
- U-MRG-14K, MedReasoner, MedPLIB, MedSAM2 and the source datasets remain under their own terms.

