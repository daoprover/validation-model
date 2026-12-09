"""Re-queue the four tip-seed networks after CUDA out-of-memory failures (2026-12-09).

The `_ssd2` tip seeds (lane A, ~2 GB each) failed with CUDA OOM while an as-of network (lane B, ~8 GB) shared
the 12 GB GPU. Same commands under new ids (`_ssd2` -> `_ssd3`), lane A, held by runs/queue.pause.A until the
last as-of network is done; from then on only ~2 GB networks share the GPU (tip seeds in A, placement in B).
Training resumes from a run's last.pt where the failed job left one.
"""
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"
IDS = ["gine_v_12_0_s43_20261206_ssd2", "sage_ae_v_12_0_s43_20261206_ssd2",
       "gine_v_12_0_s44_20261206_ssd2", "sage_ae_v_12_0_s44_20261206_ssd2"]


def main(apply=False):
    lines = {l.split("\t")[0]: l.split("\t") for l in (RUNS / "gpu_queue.txt").read_text().splitlines()
             if l and not l.startswith("#")}
    status = {}
    for line in (RUNS / "queue_status.tsv").read_text(errors="replace").splitlines():
        parts = line.strip("\x00").split("\t")
        if len(parts) >= 2:
            status[parts[0]] = parts[1]
    new = []
    for run_id in IDS:
        assert status.get(run_id) == "failed", (run_id, status.get(run_id))
        g = list(lines[run_id])
        g[0] = run_id[:-5] + "_ssd3"
        assert g[0] not in status and g[0] not in lines, g[0]
        g[3] += " [r3: after CUDA OOM next to an as-of network]"
        new.append(g)
    if apply:
        (RUNS / "queue.pause.A").touch()
        with open(RUNS / "gpu_queue.txt", "a") as handle:
            handle.write("# 2026-12-09: tip seeds _ssd2 failed with CUDA OOM next to an as-of network; re-queued as _ssd3 (scripts/queue_ssd3.py), lane A held by queue.pause.A until the as-of networks are done\n")
            handle.write("".join("\t".join(g) + "\n" for g in new))
    print("new:", [g[0] for g in new])


if __name__ == "__main__":
    main(apply="--apply" in sys.argv[1:])
