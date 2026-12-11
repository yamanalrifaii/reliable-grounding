"""CLI: check run directories against ``schema/predictions.md``.

    python -m inference.common.validate runs/medreasoner-soft-7b/dryrun [more run dirs]

Exits 1 if any run has problems (each printed on its own line).
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .writer import validate_run


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m inference.common.validate", description=__doc__.split("\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--skip-masks", action="store_true", help="do not open mask PNGs")
    args = ap.parse_args(argv)
    failed = 0
    for run_dir in args.run_dirs:
        problems = validate_run(run_dir, check_masks=not args.skip_masks)
        if problems:
            failed += 1
            print(f"{run_dir}: {len(problems)} problem(s)")
            for p in problems:
                print(f"  {p}")
        else:
            print(f"{run_dir}: OK")
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
