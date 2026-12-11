"""Strip or restore the U-MRG-14K question text in benchmark/items.jsonl.

The public repository does not redistribute the benchmark's questions: `query` and
`prompt_medreasoner` are null in the shipped items.jsonl. This script puts them back from the
U-MRG-14K test parquet shards (Hugging Face `zzzyzh/U_MRG_14k`, revision
c09466bec193fc4600d1cfacde3e15918ba7e2a4), row by row (`parquet_file`, `parquet_row`), writing the file
exactly as benchmark/build_items.py does, so its SHA-256 matches the pre-registration manifest
(docs/power/outputs/prereg_sha256.txt) again.

    # 1. download the two test shards (about 380 MB)
    huggingface-cli download zzzyzh/U_MRG_14k --repo-type dataset \\
        --revision c09466bec193fc4600d1cfacde3e15918ba7e2a4 \\
        --include "data/test-*.parquet" --local-dir data/umrg14k_hf
    # 2. restore the questions and check the hash
    python -m benchmark.restore_questions --parquet-dir data/umrg14k_hf/data

    python -m benchmark.restore_questions --strip      # maintainers: remove the questions again
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "benchmark" / "items.jsonl"
MANIFEST = ROOT / "docs" / "power" / "outputs" / "prereg_sha256.txt"
FIELDS = ("query", "prompt_medreasoner")
# items.jsonl query = extra_info.problem; prompt_medreasoner = prompt[0].content (benchmark/build_items.py)


def _expected_sha() -> str | None:
    if not MANIFEST.exists():
        return None
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == "benchmark/items.jsonl":
            return parts[0]
    return None


def _write(items: list[dict], path: Path) -> str:
    payload = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)   # as build_items.py
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", default=str(ITEMS))
    ap.add_argument("--parquet-dir", help="directory with test-00000-of-00002.parquet and test-00001-of-00002.parquet")
    ap.add_argument("--strip", action="store_true", help="set the question fields to null instead")
    args = ap.parse_args(argv)
    path = Path(args.items)
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if args.strip:
        for it in items:
            for k in FIELDS:
                it[k] = None
        print(f"stripped {len(items)} items -> {path} (sha256 {_write(items, path)})")
        return 0

    if not args.parquet_dir:
        ap.error("--parquet-dir is required to restore (see the module docstring)")
    import pyarrow.parquet as pq
    tables: dict[str, dict[str, list]] = {}
    for it in items:
        f = it["parquet_file"]
        if f not in tables:
            t = pq.read_table(Path(args.parquet_dir) / f, columns=["prompt", "extra_info"])
            tables[f] = {"query": [e["problem"] for e in t.column("extra_info").to_pylist()],
                         "prompt_medreasoner": [p[0]["content"] for p in t.column("prompt").to_pylist()]}
        for k in FIELDS:
            it[k] = tables[f][k][int(it["parquet_row"])]
    sha = _write(items, path)
    want = _expected_sha()
    ok = want is None or sha == want
    print(f"restored {len(items)} items -> {path}\nsha256 {sha}" + ("" if want is None else
          f"\nmanifest {want}: {'MATCH' if ok else 'MISMATCH'}"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
