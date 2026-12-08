"""Re-queue the SSD jobs after the cache is on the (ext4) SSD (2026-12-08/09).

The first `_ssd` lines (scripts/queue_ssd.py) were skipped when the NTFS copy failed; this appends the same lines
under new ids (`_ssd` -> `_ssd2`, `ident_ssd_` -> `ident_ssd2_`), skips the pending `_hdd` twins (the running
GINE (a) resumes from its last.pt in the same run directory: the cache records are bit-identical, checked per
file), and puts the as-of seeds and the placement jobs in lane B. Commands are unchanged (configs of tag w3c,
cache_dir /media/sempai/data/validation-model/cache_v4, guard on runs/checks/cache_ssd.ok).
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
LANE_B = ("gine_asof_", "sage_ae_asof_", "gine_v_14_")


def main(apply=False):
    lines = [l.split("\t") for l in (RUNS / "gpu_queue.txt").read_text().splitlines() if l and not l.startswith("#")]
    status = {}
    for line in (RUNS / "queue_status.tsv").read_text(errors="replace").splitlines():
        parts = line.strip("\x00").split("\t")
        if len(parts) >= 2:
            status[parts[0]] = parts[1]
    ssd = [f for f in lines if f[0].endswith("_ssd") or f[0].startswith("ident_ssd_")]
    assert len(ssd) == 12, len(ssd)
    new, lane_b = [], []
    for f in ssd:
        g = list(f)
        g[0] = f[0].replace("ident_ssd_", "ident_ssd2_") if f[0].startswith("ident_ssd_") else f[0][:-4] + "_ssd2"
        assert g[0] not in status, g[0]
        g[3] += " [r2: cache on the ext4 SSD]"
        new.append(g)
        if g[0].startswith(LANE_B):
            lane_b.append(g[0])
    hdd = [f[0] for f in lines if f[0].endswith("_hdd") and status.get(f[0]) not in ("done", "failed", "skipped")]
    if apply:
        for run_id in hdd:
            (RUNS / f"queue.skip.{run_id}").touch()
        with open(RUNS / "gpu_queue.txt", "a") as handle:
            handle.write("# 2026-12-09: cache copied to the ext4 SSD and verified; SSD jobs re-queued as _ssd2 (scripts/queue_ssd2.py); pending _hdd twins skipped\n")
            handle.write("".join("\t".join(g) + "\n" for g in new))
        with open(RUNS / "lanes.tsv", "a") as handle:
            handle.write("".join(f"{run_id}\tB\n" for run_id in lane_b))
    print("new:", [g[0] for g in new])
    print("lane B:", lane_b)
    print("skip:", hdd)


if __name__ == "__main__":
    main(apply="--apply" in sys.argv[1:])
