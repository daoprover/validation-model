#!/usr/bin/env python3
"""Serial job queue for the paper re-validation run (Run plan §2.3-§2.4).

One job at a time: GNN training and GPU re-scoring ("gpu") and disk-heavy CPU passes ("disk")
share this single queue, so they never overlap. Disk-light CPU jobs do not go through here.

Queue file runs/gpu_queue.txt, one job per line, tab-separated, '#' starts a comment:
    run_id  class  workstream  purpose  config  seed  outputs  command
Agents only APPEND lines. The runner never edits the queue file.

State file runs/queue_status.tsv (append-only): run_id, status, time, detail.
The last status of a run_id wins. Terminal: done, failed, skipped. A job whose last status is
"running" (power loss, reboot, unit stop) is started again: every queued command must be resumable
(GNN training resumes from last.pt; scripts skip finished outputs).

Control files: runs/queue.pause (do not start new jobs), runs/queue.skip.<run_id> (mark skipped).
Every start/end is appended to runs/RUNLOG.csv; runs/QUEUE.md shows the live queue.
"""
import csv
import datetime as dt
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/home/sempai/Projects/validation-model")
FROZEN = Path("/home/sempai/Projects/vm-frozen")
RUNS = REPO / "runs"
QUEUE = RUNS / "gpu_queue.txt"
STATUS = RUNS / "queue_status.tsv"
RUNLOG = RUNS / "RUNLOG.csv"
VIEW = RUNS / "QUEUE.md"
LOGS = RUNS / "logs"
DRIVE = "/mnt/mydrive"
FIELDS = ["run_id", "class", "workstream", "purpose", "config", "seed", "outputs", "command"]
RUNLOG_FIELDS = ["run_id", "workstream", "purpose", "config", "seed", "commit", "start", "end", "status", "outputs"]
TERMINAL = {"done", "failed", "skipped"}

child = None
stopping = False


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def read_queue():
    jobs = []
    if not QUEUE.exists():
        return jobs
    for n, line in enumerate(QUEUE.read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != len(FIELDS):
            print(f"[{now()}] queue line {n} has {len(parts)} fields, expected {len(FIELDS)}: ignored", flush=True)
            continue
        jobs.append(dict(zip(FIELDS, (p.strip() for p in parts))))
    return jobs


def read_status():
    last = {}
    if STATUS.exists():
        for line in STATUS.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                last[parts[0]] = parts[1]
    return last


def set_status(run_id, status, detail=""):
    with STATUS.open("a") as f:
        f.write(f"{run_id}\t{status}\t{now()}\t{detail}\n")


def runlog(job, commit, start, end, status):
    new = not RUNLOG.exists()
    with RUNLOG.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUNLOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"run_id": job["run_id"], "workstream": job["workstream"], "purpose": job["purpose"],
                    "config": job["config"], "seed": job["seed"], "commit": commit, "start": start, "end": end,
                    "status": status, "outputs": job["outputs"]})


def commit_of(job):
    # Code tree = the first worktree path (/home/sempai/Projects/vm-*) named in the command, else the main repo.
    import re
    m = re.search(r"/home/sempai/Projects/(vm-[A-Za-z0-9_.-]+)", job["command"])
    tree = Path("/home/sempai/Projects") / m.group(1) if m else REPO
    try:
        h = subprocess.run(["git", "-C", str(tree), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(tree), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return f"{tree.name}@{h}{'+dirty' if dirty else ''}"
    except subprocess.CalledProcessError:
        return f"{tree.name}@unknown"


def write_view(jobs, status, current=None):
    lines = [f"# GPU / disk-slot queue (updated {now()})", "",
             "| # | run_id | class | workstream | purpose | status |", "| --- | --- | --- | --- | --- | --- |"]
    for i, j in enumerate(jobs, 1):
        s = status.get(j["run_id"], "queued")
        if current and j["run_id"] == current:
            s = "**running**"
        lines.append(f"| {i} | {j['run_id']} | {j['class']} | {j['workstream']} | {j['purpose']} | {s} |")
    if (RUNS / "queue.pause").exists():
        lines += ["", "**Paused** (runs/queue.pause exists): no new job starts."]
    VIEW.write_text("\n".join(lines) + "\n")


def mounted():
    return os.path.ismount(DRIVE)


def on_term(signum, frame):
    global stopping
    stopping = True
    if child is not None and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def main():
    global child
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"[{now()}] queue runner started (pid {os.getpid()})", flush=True)
    while not stopping:
        jobs, status = read_queue(), read_status()
        for j in jobs:
            skip = RUNS / f"queue.skip.{j['run_id']}"
            if skip.exists() and status.get(j["run_id"]) not in TERMINAL:
                set_status(j["run_id"], "skipped", "skip file")
                status[j["run_id"]] = "skipped"
        write_view(jobs, status)
        pending = [j for j in jobs if status.get(j["run_id"]) not in TERMINAL]
        if not pending or (RUNS / "queue.pause").exists() or not mounted():
            if pending and not mounted():
                print(f"[{now()}] {DRIVE} not mounted; waiting", flush=True)
            for _ in range(30):
                if stopping:
                    break
                time.sleep(2)
            continue
        job = pending[0]
        resumed = status.get(job["run_id"]) == "running"
        start, commit = now(), commit_of(job)
        set_status(job["run_id"], "running", "resumed" if resumed else "started")
        runlog(job, commit, start, "", "resumed" if resumed else "started")
        write_view(jobs, read_status(), current=job["run_id"])
        log = LOGS / f"{job['run_id']}.log"
        print(f"[{now()}] start {job['run_id']} ({'resume' if resumed else 'new'}): {job['command']}", flush=True)
        with log.open("a") as out:
            out.write(f"\n===== {now()} {'RESUME' if resumed else 'START'} {job['run_id']} commit {commit}\n"
                      f"===== {job['command']}\n")
            out.flush()
            env = dict(os.environ, PAPER_RUN_ID=job["run_id"], PYTHONUNBUFFERED="1")
            child = subprocess.Popen(["/usr/bin/bash", "-c", job["command"]], cwd=REPO, stdout=out,
                                     stderr=subprocess.STDOUT, start_new_session=True, env=env)
            rc = child.wait()
        child = None
        end = now()
        if stopping:
            # Unit stopped or machine shutting down: leave the job "running" so it resumes next start.
            runlog(job, commit, start, end, f"interrupted(rc={rc})")
            print(f"[{now()}] stopped during {job['run_id']} (rc {rc}); it resumes on next start", flush=True)
            break
        final = "done" if rc == 0 else "failed"
        set_status(job["run_id"], final, f"rc={rc}")
        runlog(job, commit, start, end, final if rc == 0 else f"failed(rc={rc})")
        print(f"[{now()}] {final} {job['run_id']} (rc {rc})", flush=True)
        write_view(read_queue(), read_status())
    print(f"[{now()}] queue runner exiting", flush=True)


if __name__ == "__main__":
    sys.exit(main())
