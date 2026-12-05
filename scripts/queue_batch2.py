#!/usr/bin/env python3
"""Append the batch-2 jobs (paper-run-2026-12-w2) to runs/gpu_queue.txt, in the order of the executed plan §10.

Dev-code jobs are guarded on runs/checks/identity_w2.ok (C38: GINE v_12_0 re-scored with the dev code must
reproduce the stored validation scores). Frozen-code jobs (tip seeds, placement ii) are not guarded.
Run once; refuses to append run ids that are already in the queue.
"""
import hashlib
from pathlib import Path

REPO = Path("/home/sempai/Projects/validation-model")
D = "/home/sempai/Projects/vm-run-w2"
F = "/home/sempai/Projects/vm-frozen"
P = "/home/sempai/miniconda3/envs/dao/bin/python"
DATE = "20261206"
GUARD = "test -f runs/checks/identity_w2.ok"
SCORE = f"bash {D}/data/models/paper/asof/score_gnn.sh"
jobs = []


def job(run_id, cls, ws, purpose, config, seed, outputs, command):
    jobs.append([run_id, cls, ws, purpose, config, str(seed), outputs, command])


def sha_check(path):
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return f'echo "{h}  {path}" | sha256sum -c --quiet'


def frozen_score(cfg, name):
    """Score a run trained with frozen code by the frozen ensemble member path (same code as the stored scores)."""
    return (f"{P} -W ignore -c \"import sys, logging; sys.path.insert(0, '{F}'); logging.basicConfig(level=logging.INFO); "
            f"from evaluation.ensemble import member_scores; m = {{'name': '{name}', 'kind': 'gnn', 'hyperparams': '{cfg}'}}; "
            f"[member_scores(m, s, logging.getLogger('score')) for s in ('valid', 'test')]\"")


# C38 identity check of the dev code on the GPU scoring path.
gcfg = f"{D}/models/gnn/gine/hyperparams_v8_nc.json"
out = "/mnt/mydrive/validation-model/paper_run/rescore/identity_w2_gine_v_12_0_valid.npz"
job(f"ident_gine_v_12_0_w2_{DATE}", "gpu", "W5/C38", "re-score identity: GINE v_12_0 validation with dev code = stored",
    gcfg, 42, "runs/checks/identity_w2_gine_v_12_0_valid.json",
    f"mkdir -p runs/checks && ( test -e {out} || {P} -W ignore {D}/evaluation/rescore_identity.py produce --queue-job "
    f"--hyperparams {gcfg} --kind gnn --split valid --out {out} ) && {P} {D}/evaluation/rescore_identity.py compare "
    f"--fresh {out} --stored data/models/v8/gine/v_12_0/scores_valid.npz --atol 1e-6 "
    f"--out runs/checks/identity_w2_gine_v_12_0_valid.json && touch runs/checks/identity_w2.ok")

# W2.1 scoring of v_12_1 + W2.2 reliance check (approximate table, mean-replace variants).
loop = " && ".join(f"{SCORE} models/gnn/gine/hyperparams_paper_{c}.json data/models/v8/gine_asof/v_12_1/best.pt gine_{c}"
                   for c in ("v12_1_approx", "v12_1_rel_rate_recv", "v12_1_rel_rate", "v12_1_rel_recv"))
job(f"score_gine_v_12_1_w2_{DATE}", "gpu", "W2.1/W2.2", "score v_12_1 (approx table) + reliance check (mean-replace rate/recv)",
    f"{D}/models/gnn/gine/hyperparams_paper_v12_1_approx.json", 42, "data/models/paper/gine_asof/*", f"{GUARD} && {loop}")

# W4.1(b) 2024 GINE on our inputs.
c = f"{D}/models/gnn/gine/hyperparams_2024_b_ours.json"
job(f"gine2024_v_13_1_s42_{DATE}", "gpu", "W4.1b", "2024 GINE (b): literal 2024 net, typed_chain tip, Adam 1e-4; train + score",
    c, 42, "data/models/w4/gine_2024/v_13_1",
    f"{GUARD} && {P} -W ignore {D}/cli.py train-gat --hyperparams {c} --verbose 1 && "
    f"{SCORE} models/gnn/gine/hyperparams_2024_b_ours.json data/models/w4/gine_2024/v_13_1/best.pt gine2024_v_13_1")

# W2.3 exact as-of pass (disk slot, no GNN alongside), then the exact tree feature export.
X = f"{D}/data/models/paper/asof/exact_asof_pass.py"
R = f"systemd-run --user --scope -q -p MemoryMax=20G {P} -W ignore {X}"
job(f"exact_asof_pass_{DATE}", "disk", "W2.3", "exact as-of pass: per-address counters at each graph's end height; exact node table, v4a/v5a; export",
    X, 42, "/mnt/mydrive/validation-model/paper_run/asof_exact",
    f"test -f runs/graph_meta.npz && {R} tip-check && {R} timing --start 900000 --count 300 && "
    f"{R} run --meta runs/graph_meta.npz && {R} validate && {R} export-features")

# Re-score on the exact table (decision 0.4 input) and the tip networks on exact statistics (descriptive).
job(f"score_exact_w2_{DATE}", "gpu", "W2.3", "score v_12_1, GINE v_12_0, SAGE+AE v_12_0 on the exact table",
    f"{D}/models/gnn/gine/hyperparams_paper_v12_1_exact.json", 42, "data/models/paper/*_exact",
    f"{GUARD} && {SCORE} models/gnn/gine/hyperparams_paper_v12_1_exact.json data/models/v8/gine_asof/v_12_1/best.pt gine_v12_1_exact && "
    f"{SCORE} models/gnn/gine/hyperparams_paper_v12_0_on_exact.json data/models/v8/gine/v_12_0/best.pt gine_v12_0_on_exact && "
    f"{SCORE} models/gnn/encoder/hyperparams_paper_sage_v12_0_on_exact.json data/models/v8/sage_autoencoder/v_12_0/best.pt sage_v12_0_on_exact")

# W2.4 SAGE+AE as-of on the exact table.
c = f"{D}/models/gnn/encoder/hyperparams_v8_nc_asof_exact.json"
job(f"sage_ae_v_12_2_s42_{DATE}", "gpu", "W2.4", "SAGE+AE as-of (exact table); train + score", c, 42,
    "data/models/v8/sage_autoencoder_asof/v_12_2",
    f"{GUARD} && {P} -W ignore {D}/cli.py train-gat --hyperparams {c} --verbose 1 && "
    f"{SCORE} models/gnn/encoder/hyperparams_v8_nc_asof_exact.json data/models/v8/sage_autoencoder_asof/v_12_2/best.pt sage_v12_2_exact")

# W4.1(a) 2024 GINE on thesis inputs.
c = f"{D}/models/gnn/gine/hyperparams_2024_a_thesis.json"
job(f"gine2024_v_13_0_s42_{DATE}", "gpu", "W4.1a", "2024 GINE (a): address projection, thesis features; train + score", c, 42,
    "data/models/w4/gine_2024/v_13_0",
    f"{GUARD} && {P} -W ignore {D}/cli.py train-gat --hyperparams {c} --verbose 1 && "
    f"{SCORE} models/gnn/gine/hyperparams_2024_a_thesis.json data/models/w4/gine_2024/v_13_0/best.pt gine2024_v_13_0")

# W3.1 tip seeds (frozen code, configs from the tag), seed pairs kept together.
for seed in (43, 44):
    for kind, sub, name, rdir in (("gine", "gine", "gine_nc", "data/models/v8/gine"),
                                  ("sage_ae", "encoder", "sage_autoencoder_nc", "data/models/v8/sage_autoencoder")):
        c = f"{D}/models/gnn/{sub}/hyperparams_v8_nc_s{seed}.json"
        run_dir = f"{rdir}/v_12_0_s{seed}"
        job(f"{kind}_v_12_0_s{seed}_{DATE}", "gpu", "W3.1", f"tip seed {seed}: {kind} v_12_0 (frozen code); train + score",
            c, seed, run_dir,
            f"{sha_check(c)} && {P} -W ignore {F}/cli.py train-gat --hyperparams {c} --verbose 1 && "
            f"test -f {run_dir}/final.pt && {frozen_score(c, name)} && "
            f"test -f {run_dir}/scores_valid.npz && test -f {run_dir}/scores_test.npz")

# W4.5 placement control: (i) dev code (shuffle transform), (ii) frozen code (JSON only).
c = f"{D}/models/gnn/gine/hyperparams_place_i_shuffle.json"
job(f"gine_v_14_0_s42_{DATE}", "gpu", "W4.5i", "placement (i): node statistics shuffled within graph, tip table; train + score",
    c, 42, "data/models/w4/placement/v_14_0",
    f"{GUARD} && {P} -W ignore {D}/cli.py train-gat --hyperparams {c} --verbose 1 && "
    f"{SCORE} models/gnn/gine/hyperparams_place_i_shuffle.json data/models/w4/placement/v_14_0/best.pt gine_v_14_0")
c = f"{D}/models/gnn/gine/hyperparams_place_ii_v5.json"
job(f"gine_v_14_1_s42_{DATE}", "gpu", "W4.5ii", "placement (ii): typed nodes + graph-level v5 (frozen code); train + score",
    c, 42, "data/models/w4/placement/v_14_1",
    f"{sha_check(c)} && {P} -W ignore {F}/cli.py train-gat --hyperparams {c} --verbose 1 && "
    f"test -f data/models/w4/placement/v_14_1/final.pt && {frozen_score(c, 'gine_place_ii')} && "
    f"test -f data/models/w4/placement/v_14_1/scores_valid.npz")

queue = REPO / "runs/gpu_queue.txt"
existing = {l.split("\t")[0] for l in queue.read_text().splitlines() if l and not l.startswith("#")}
dup = [j[0] for j in jobs if j[0] in existing]
if dup:
    raise SystemExit(f"already queued: {dup}")
for j in jobs:
    assert len(j) == 8 and all("\t" not in x and "\n" not in x for x in j), j[0]
with queue.open("a") as f:
    for j in jobs:
        f.write("\t".join(j) + "\n")
print(f"appended {len(jobs)} jobs:", *[j[0] for j in jobs], sep="\n  ")
