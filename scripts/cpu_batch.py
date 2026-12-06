#!/usr/bin/env python3
"""Run a list of disk-light CPU jobs serially (tree models from the exported feature matrices, harness runs)
and log every one to runs/RUNLOG.csv like the queue runner does (rule 1.8).

Usage: python scripts/cpu_batch.py <jobs.tsv>
jobs.tsv: one job per line, tab-separated: run_id, workstream, purpose, config, seed, outputs, command.
A job whose run_id already has status "done" in runs/cpu_status.tsv is skipped, so a batch can be re-run.
Commands run from the main repo; the code tree is recorded from the first /home/sempai/Projects/vm-* path.
"""
import csv
import datetime as dt
import re
import subprocess
import sys
from pathlib import Path

REPO = Path("/home/sempai/Projects/validation-model")
RUNLOG = REPO / "runs/RUNLOG.csv"
STATUS = REPO / "runs/cpu_status.tsv"
LOGS = REPO / "runs/logs"
FIELDS = ["run_id", "workstream", "purpose", "config", "seed", "commit", "start", "end", "status", "outputs"]


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def commit_of(cmd):
    m = re.search(r"/home/sempai/Projects/(vm-[A-Za-z0-9_.-]+)", cmd)
    tree = Path("/home/sempai/Projects") / m.group(1) if m else REPO
    h = subprocess.run(["git", "-C", str(tree), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    return f"{tree.name}@{h}"


def log_row(row):
    new = not RUNLOG.exists()
    with RUNLOG.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


done = set()
if STATUS.exists():
    for line in STATUS.read_text().splitlines():
        p = line.split("\t")
        if len(p) > 1 and p[1] == "done":
            done.add(p[0])
failures = 0
for line in Path(sys.argv[1]).read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    run_id, ws, purpose, config, seed, outputs, cmd = line.split("\t")
    if run_id in done:
        print(f"skip {run_id} (done)", flush=True)
        continue
    start, commit = now(), commit_of(cmd)
    print(f"[{start}] start {run_id}", flush=True)
    with (LOGS / f"{run_id}.log").open("a") as out:
        out.write(f"\n===== {start} START {run_id} commit {commit}\n===== {cmd}\n")
        out.flush()
        rc = subprocess.run(["/usr/bin/bash", "-c", cmd], cwd=REPO, stdout=out, stderr=subprocess.STDOUT).returncode
    status = "done" if rc == 0 else f"failed(rc={rc})"
    with STATUS.open("a") as f:
        f.write(f"{run_id}\t{'done' if rc == 0 else 'failed'}\t{now()}\trc={rc}\n")
    log_row({"run_id": run_id, "workstream": ws, "purpose": purpose, "config": config, "seed": seed, "commit": commit,
             "start": start, "end": now(), "status": status, "outputs": outputs})
    print(f"[{now()}] {status} {run_id}", flush=True)
    failures += rc != 0
sys.exit(1 if failures else 0)
