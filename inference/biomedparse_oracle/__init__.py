"""BiomedParse v1 given the oracle target name (text-prompted specialist baseline).

* :mod:`.vocab` - U-MRG category -> BiomedParse target mapping, p-value keys,
  and the coverage report (``python -m inference.biomedparse_oracle.vocab``).
* :mod:`.model` - BiomedParse v1 inference exactly as upstream ``example_prediction.py``
  (heavy imports inside), plus a dry-run stub.
* :mod:`.run`   - the CLI.
"""
