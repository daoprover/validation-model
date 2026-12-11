"""Queue clean retrains of the three tip seeds that resumed from OOM-skipped checkpoints (2026-12-11).

GINE v_12_0 s43/s44 and SAGE+AE v_12_0 s44 (_ssd3) resumed from last.pt files whose first epochs skipped CUDA-OOM
batches. These jobs retrain them from scratch into new run dirs (v_12_0_s43c / _s44c, configs from tag
paper-run-2026-12-w3e) and fail unless every epoch used all its batches (scripts/check_no_skipped.py).
Command = the _ssd3 command with the config path, its SHA-256 and the run dir swapped, plus the check before scoring.
Lanes: GINE s43c and SAGE+AE s44c in A, GINE s44c in B (two ~2 GB tip networks at most; no as-of network queued).
"""
import hashlib
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"
W3C, W3E = "/home/sempai/Projects/vm-run-w3c", "/home/sempai/Projects/vm-run-w3e"
PY = "/home/sempai/miniconda3/envs/dao/bin/python"
JOBS = [  # old _ssd3 id, old config (w3c), new config (w3e), old dir, new dir, lane
    ("gine_v_12_0_s43_20261206_ssd3", "models/gnn/gine/hyperparams_v8_nc_s43_ssd.json",
     "models/gnn/gine/hyperparams_v8_nc_s43c.json", "data/models/v8/gine/v_12_0_s43", "data/models/v8/gine/v_12_0_s43c", "A"),
    ("gine_v_12_0_s44_20261206_ssd3", "models/gnn/gine/hyperparams_v8_nc_s44_ssd.json",
     "models/gnn/gine/hyperparams_v8_nc_s44c.json", "data/models/v8/gine/v_12_0_s44", "data/models/v8/gine/v_12_0_s44c", "B"),
    ("sage_ae_v_12_0_s44_20261206_ssd3", "models/gnn/encoder/hyperparams_v8_nc_s44_ssd.json",
     "models/gnn/encoder/hyperparams_v8_nc_s44c.json", "data/models/v8/sage_autoencoder/v_12_0_s44",
     "data/models/v8/sage_autoencoder/v_12_0_s44c", "A"),
]


def main(apply=False):
    lines = {l.split("\t")[0]: l.split("\t") for l in (RUNS / "gpu_queue.txt").read_text().splitlines()
             if l and not l.startswith("#")}
    new, lanes = [], []
    for old_id, old_cfg, new_cfg, old_dir, new_dir, lane in JOBS:
        g = list(lines[old_id])
        new_id = old_id.replace("_20261206_ssd3", "c_20261211")
        assert new_id not in lines and not (RUNS.parent / new_dir).exists(), new_id
        old_sha = hashlib.sha256(Path(W3C, old_cfg).read_bytes()).hexdigest()
        new_sha = hashlib.sha256(Path(W3E, new_cfg).read_bytes()).hexdigest()
        cmd = g[7]
        for a, b in ((f"{W3C}/{old_cfg}", f"{W3E}/{new_cfg}"), (old_sha, new_sha), (old_dir + "/", new_dir + "/")):
            assert a in cmd, a
            cmd = cmd.replace(a, b)
        test_final = f"test -f {new_dir}/final.pt && "
        assert test_final in cmd
        cmd = cmd.replace(test_final, test_final + f"{PY} -I {W3E}/scripts/check_no_skipped.py {new_dir} && ")
        assert W3C not in cmd and old_dir + "/" not in cmd
        g[0], g[6], g[7] = new_id, new_dir, cmd
        g[3] = g[3].split(" [")[0].replace("(frozen code)", "(frozen code, configs w3e)") + \
            " [clean retrain from scratch, new run dir; fails if any epoch skipped batches]"
        new.append(g)
        if lane != "A":
            lanes.append(f"{new_id}\t{lane}\n")
    if apply:
        with open(RUNS / "lanes.tsv", "a") as handle:
            handle.write("".join(lanes))
        with open(RUNS / "gpu_queue.txt", "a") as handle:
            handle.write("# 2026-12-11: clean retrains of the three tip seeds that resumed from OOM-skipped checkpoints (scripts/queue_clean.py), new run dirs _s43c/_s44c, tag w3e\n")
            handle.write("".join("\t".join(g) + "\n" for g in new))
    for g in new:
        print(g[0], g[6], "\n ", g[7], "\n")


if __name__ == "__main__":
    main(apply="--apply" in sys.argv[1:])
