"""Fail unless every epoch of a training run used all its batches.

Usage: python scripts/check_no_skipped.py <run dir> [<run dir> ...]

Reads <run dir>/history.jsonl and exits 1 if any epoch logged skipped_batches > 0 (the training loop skips
batches that hit CUDA out of memory and carries on), if the field is missing, or if the history is empty.
Added 2026-12-11 for the clean tip-seed retrains (_s43c/_s44c).
"""
import json
import sys
from pathlib import Path


def check(run_dir):
    rows = [json.loads(l) for l in (Path(run_dir) / "history.jsonl").read_text().splitlines() if l.strip()]
    bad = [(r.get("epoch"), r.get("skipped_batches")) for r in rows if r.get("skipped_batches") != 0]
    print(f"{run_dir}: {len(rows)} epochs, epochs with skipped batches: {bad or 'none'}")
    return bool(rows) and not bad


if __name__ == "__main__":
    sys.exit(0 if all([check(d) for d in sys.argv[1:]]) else 1)
