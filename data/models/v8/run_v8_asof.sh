#!/usr/bin/env bash
# v8 no-future-data check: GINE with node statistics as of each graph's own time
# (node_chain_asof_v1.npy, build_node_chain_asof.py), then ensemble e_8_3 = e_6_1 members
# (v5 members + as-of tabular models) + this GINE. Runs after run_v8_gnn.sh: one GNN at a time.
# Restartable like run_v8_gnn.sh. New output dirs only.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v8/pipeline_v8.log
TABLE=/mnt/mydrive/validation-model/v2/split_v4/chain_features/node_chain_asof_v1.npy
log() { echo "[$(date '+%F %T')] v8 asof: $*" >> "$LOG"; }
step() {
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" >> "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
log "waiting for the v8 GNN stage"
until grep -qs "v8 gnn: all done" "$LOG"; do
    if ! systemctl --user is-active -q v8-after-index && ! systemctl --user is-active -q v8-gnn; then
        grep -qs "v8 gnn: all done" "$LOG" && break
        log "FAILED: the v8 GNN stage stopped before finishing; restart it, then this unit"; exit 1
    fi
    sleep 60
done
[ -f "$TABLE" ] || { log "FAILED: $TABLE is missing"; exit 1; }
cat "$TABLE" > /dev/null
C=models/gnn/gine/hyperparams_v8_nc_asof.json; O=data/models/v8/gine_asof; V=v_12_1
mkdir -p "$O" data/models/v8/ensemble
[ -f "$O/$V/final.pt" ] || step "$O $V train" "$O/train_$V.log" $PY -W ignore cli.py train-gat --hyperparams "$C" --verbose 1 || exit 1
[ -f "$O/$V/threshold.jsonl" ] || step "$O $V tune-threshold" "$O/tune_threshold_$V.log" $PY -W ignore cli.py tune-threshold --hyperparams "$C" || exit 1
[ -f "$O/$V/test.jsonl" ] || step "$O $V test" "$O/test_$V.log" $PY -W ignore cli.py test-gat --hyperparams "$C" --verbose 1 || exit 1
[ -f data/models/v8/ensemble/e_8_3/result.json ] || step "ensemble e_8_3" data/models/v8/ensemble/ensemble_e_8_3.log $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v8_nc_asof.json || exit 1
log "all done"
