"""Move the remaining GNN jobs of the GPU queue to the verified SSD copy of the graph cache (2026-12-08).

For each pending job: a new line <run_id>_ssd whose command is the old one with
  * the config replaced by its *_ssd.json twin in ../vm-run-w3c (tag paper-run-2026-12-w3c: code identical
    to w3b, which is identical to w2 outside report/; only dataset.cache_dir differs in the config),
  * cli.py / score_gnn.sh / rescore of vm-run-w2 and vm-run-w3b taken from vm-run-w3c (score_gnn.sh resolves
    the config inside its own tree); vm-frozen code stays vm-frozen,
  * config sha256 checks recomputed,
  * a guard in front: the SSD is mounted, its index.pkl exists, and runs/checks/cache_ssd.ok was written by the
    identity job (copy verified + GINE v_12_0 re-score from the SSD within the C38 tolerance).
The order is kept, and an identity job comes first. Prints the lines; the old jobs get queue.skip files only
with --apply.
"""
import hashlib
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
W3C = "/home/sempai/Projects/vm-run-w3c"
PY = "/home/sempai/miniconda3/envs/dao/bin/python"
SSD_INDEX = "/media/sempai/data/validation-model/cache_v4/v1_fanout100_seed42/index.pkl"
GUARD = f"mountpoint -q /media/sempai/data && test -s {SSD_INDEX} && test -f runs/checks/cache_ssd.ok"
JOBS = ["gine2024_v_13_0_s42_20261206", "gine_v_12_0_s43_20261206", "sage_ae_v_12_0_s43_20261206",
        "gine_v_12_0_s44_20261206", "sage_ae_v_12_0_s44_20261206", "gine_asof_v_12_2_s43_20261208",
        "sage_ae_asof_v_12_2_s43_20261208", "gine_asof_v_12_2_s44_20261208", "sage_ae_asof_v_12_2_s44_20261208",
        "gine_v_14_0_s42_20261206", "gine_v_14_1_s42_20261206"]
CONFIG = re.compile(r"(/home/sempai/Projects/vm-run-(?:w2|w3b)/)?(models/gnn/[A-Za-z0-9_/]+?)\.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def convert(command):
    def config(match):
        relative = match.group(2) + "_ssd.json"
        if not (Path(W3C) / relative).exists():
            raise SystemExit(f"missing {W3C}/{relative}")
        return (W3C + "/" if match.group(1) else "") + relative

    new = CONFIG.sub(config, command)
    new = re.sub(r"/home/sempai/Projects/vm-run-(?:w2|w3b)/", W3C + "/", new)
    # Recompute every "<sha>  <path>" check against the new config files.
    new = re.sub(r"[0-9a-f]{64}  (\S+\.json)", lambda m: f"{sha(m.group(1))}  {m.group(1)}", new)
    assert "/mnt/mydrive/validation-model/cache_v4" not in new
    return f"{GUARD} && {new}"


def main(apply=False):
    lines = {}
    for line in (REPO / "runs/gpu_queue.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            fields = line.split("\t")
            lines[fields[0]] = fields
    status = {}
    for line in (REPO / "runs/queue_status.tsv").read_text().splitlines():
        fields = line.split("\t")
        if len(fields) >= 2:
            status[fields[0]] = fields[1]
    out = []
    ident_cmd = (
        f"{PY} -c \"import json,sys; r=json.load(open('runs/checks/cache_ssd_copy.json')); sys.exit(0 if r['passed'] and r['n_missing']==0 else 1)\""
        f" && mountpoint -q /media/sempai/data && test -s {SSD_INDEX}"
        f" && ( test -e /mnt/mydrive/validation-model/paper_run/rescore/identity_ssd_gine_v_12_0_valid.npz || {PY} -W ignore {W3C}/evaluation/rescore_identity.py produce --queue-job"
        f" --hyperparams {W3C}/models/gnn/gine/hyperparams_v8_nc_ssd.json --kind gnn --split valid"
        f" --out /mnt/mydrive/validation-model/paper_run/rescore/identity_ssd_gine_v_12_0_valid.npz )"
        f" && {PY} {W3C}/evaluation/rescore_identity.py compare --fresh /mnt/mydrive/validation-model/paper_run/rescore/identity_ssd_gine_v_12_0_valid.npz"
        f" --stored data/models/v8/gine/v_12_0/scores_valid.npz --atol 1e-5 --out runs/checks/identity_ssd_gine_v_12_0_valid.json"
        f" && {PY} -c \"import json,sys; r=json.load(open('runs/checks/identity_ssd_gine_v_12_0_valid.json')); d=abs(r['ap']['fresh']-r['ap']['stored']); print(r['verdict'], r['max_abs_diff'], d); sys.exit(0 if r['verdict'] in ('IDENTICAL','WITHIN_TOLERANCE') and d<=1e-6 else 1)\""
        f" && touch runs/checks/cache_ssd.ok")
    out.append(["ident_ssd_gine_v_12_0_20261208", "gpu", "C38/SSD",
                "identity: SSD cache copy verified and GINE v_12_0 validation re-scored from the SSD = stored (atol 1e-5, |dAP| <= 1e-6)",
                f"{W3C}/models/gnn/gine/hyperparams_v8_nc_ssd.json", "42", "runs/checks/cache_ssd.ok", ident_cmd])
    for run_id in JOBS:
        if status.get(run_id) in ("done", "failed", "skipped"):
            raise SystemExit(f"{run_id} is {status[run_id]}; not moved")
        fields = list(lines[run_id])
        fields[0] = run_id + "_ssd"
        fields[3] = fields[3] + " [SSD cache copy, tag w3c]"
        fields[4] = CONFIG.sub(lambda m: W3C + "/" + m.group(2) + "_ssd.json", fields[4])
        fields[7] = convert(fields[7])
        out.append(fields)
    text = "\n".join("\t".join(f) for f in out) + "\n"
    if apply:
        for run_id in JOBS:
            (REPO / f"runs/queue.skip.{run_id}").touch()
        with open(REPO / "runs/gpu_queue.txt", "a") as handle:
            handle.write("# 2026-12-08: remaining GNN jobs moved to the verified SSD cache copy (scripts/queue_ssd.py); the old lines are skipped\n")
            handle.write(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main(apply="--apply" in sys.argv[1:])
