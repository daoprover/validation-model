#!/usr/bin/env bash
# v4: split_v4 (all split_v3 graphs + the top-up v4 graphs, balanced strategy), pruned cache,
# SAGE+AE f2, GINE f2, tabular (v1 + f2), stacked ensemble e_3_0.
# Waits for the top-up to finish; trains only if validate_topup passed (exit code 0).
# Nothing is moved or deleted: the new graphs are hard-linked into data/assets/v2/topup_v4_new.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v4/pipeline_v4.log
log() { echo "[$(date '+%F %T')] v4: $*" >> "$LOG"; }
step() {  # step <name> <logfile> <command...>
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
gnn() {  # gnn <config> <outdir> <version>
    local c=$1 o=$2 v=$3; mkdir -p "$o"
    step "$o $v train" "$o/train_$v.log" $PY -W ignore cli.py train-gat --hyperparams "$c" --verbose 1 \
      && step "$o $v tune-threshold" "$o/tune_threshold_$v.log" $PY -W ignore cli.py tune-threshold --hyperparams "$c" \
      && step "$o $v test" "$o/test_$v.log" $PY -W ignore cli.py test-gat --hyperparams "$c" --verbose 1
}
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }

log "waiting for dao-topup-v4 to finish"
while systemctl --user is-active --quiet dao-topup-v4; do sleep 60; done
[ -f data/assets/v2/scan_topup3/manifest.json ] || { log "no manifest.json: top-up did not finish; stopping"; exit 1; }

step "link new graphs into data/assets/v2/topup_v4_new" data/models/v4/link_new_graphs.log $PY - <<'EOF' || exit 1
import json, os
from pathlib import Path
targets = json.loads(Path("data/assets/v2/scan_topup3/targets.json").read_text())["targets"]
source, dest = Path("data/assets/v2/graphs"), Path("data/assets/v2/topup_v4_new")
dest.mkdir(exist_ok=True)
linked = present = 0
for _, address, _ in targets:
    graph = source / f"{address}.gexf"
    if graph.exists():
        present += 1
        if not (dest / graph.name).exists():
            os.link(graph, dest / graph.name)
            linked += 1
print(f"targets {len(targets)}, graphs {present}, newly linked {linked}")
EOF

[ -e data/assets/v2/split_v4 ] && { log "data/assets/v2/split_v4 already exists; stopping"; exit 1; }
step "split_v4 (balanced)" data/models/v4/split_v4.log $PY -W ignore dataset/split.py \
    data/assets/v2/split_v3/train data/assets/v2/split_v3/valid data/assets/v2/split_v3/test \
    data/assets/v2/split_v3/excluded data/assets/v2/topup_v4_new \
    data/assets/v2/split_v4 --seed 42 --link --workers 4 --strategy balanced --max-group 100 \
    --cache-index /media/sempai/data/validation-model/v2/cache/v1_fanout100_seed42/index.pkl || exit 1

log "waiting for validate_topup"
until grep -q "validate v4: done, exit code" "$LOG"; do sleep 60; done
if ! grep -q "validate v4: done, exit code 0" "$LOG"; then
    log "validate_topup reported failures (see data/models/v4/validate_topup_v4.log); not training"; exit 1
fi

step "cache v4 (pruned train records)" data/models/v4/build_cache.log \
    $PY -W ignore cli.py build-cache --hyperparams models/gnn/encoder/hyperparams_v4_f2.json --verbose 1 || exit 1

mkdir -p data/models/v4/tabular
( step "tabular v_7_0 (features v1)" data/models/v4/tabular/train_tabular_v_7_0.log \
      $PY -W ignore cli.py train-tabular --hyperparams models/tabular/hyperparams_v4.json
  step "tabular v_7_1 (features v2, wide grid)" data/models/v4/tabular/train_tabular_v_7_1.log \
      $PY -W ignore cli.py train-tabular --hyperparams models/tabular/hyperparams_v4_f2.json ) &

gnn models/gnn/encoder/hyperparams_v4_f2.json data/models/v4/sage_autoencoder v_7_1 &
sage=$!
sleep 600  # let SAGE+AE load and reach its peak GPU memory
if [ "$(gpu_free)" -gt 5000 ]; then
    log "GPU has $(gpu_free) MiB free: GINE trains alongside SAGE+AE"
else
    log "GPU has $(gpu_free) MiB free: GINE waits for SAGE+AE"
    wait $sage
fi
gnn models/gnn/gine/hyperparams_v4_f2.json data/models/v4/gine v_7_1 &
wait

mkdir -p data/models/v4/ensemble
step "ensemble e_3_0" data/models/v4/ensemble/ensemble_e_3_0.log \
    $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v4.json
log "all done"
