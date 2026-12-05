#!/usr/bin/env bash
# v8 GNN stage: GINE and SAGE+AE with per-node chain statistics (node_features typed_chain, graph
# features v3), one at a time, then ensembles on top of the e_7_0 members:
#   e_8_2 = e_7_0 + GINE nc, e_8_0 = e_7_0 + both nc GNNs, e_8_1 = nc GNNs in place of the f3 GNNs.
# Restartable: a finished step is skipped (final.pt / threshold.jsonl / test.jsonl / result.json),
# an interrupted training resumes from last.pt (training.resume). New output dirs only.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v8/pipeline_v8.log
TABLE=/mnt/mydrive/validation-model/v2/split_v4/chain_features/node_chain_v1.npy
log() { echo "[$(date '+%F %T')] v8 gnn: $*" >> "$LOG"; }
step() {
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" >> "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
gnn() {  # gnn <config> <outdir> <version>
    local c=$1 o=$2 v=$3; mkdir -p "$o"
    [ -f "$o/$v/final.pt" ] || step "$o $v train" "$o/train_$v.log" $PY -W ignore cli.py train-gat --hyperparams "$c" --verbose 1 || return 1
    [ -f "$o/$v/threshold.jsonl" ] || step "$o $v tune-threshold" "$o/tune_threshold_$v.log" $PY -W ignore cli.py tune-threshold --hyperparams "$c" || return 1
    [ -f "$o/$v/test.jsonl" ] || step "$o $v test" "$o/test_$v.log" $PY -W ignore cli.py test-gat --hyperparams "$c" --verbose 1 || return 1
}
ensemble() {  # ensemble <config> <version>
    [ -f "data/models/v8/ensemble/$2/result.json" ] && return 0
    step "ensemble $2" "data/models/v8/ensemble/ensemble_$2.log" $PY -W ignore cli.py ensemble --config "$1"
}
mkdir -p data/models/v8/ensemble
log "waiting for the node chain table"
until [ -f "$TABLE" ] && [ -f "${TABLE%.npy}_index.npz" ]; do sleep 60; done
cat "$TABLE" > /dev/null   # into the page cache: training reads it at random
gnn models/gnn/gine/hyperparams_v8_nc.json data/models/v8/gine v_12_0 || exit 1
ensemble models/ensemble/ensemble_v8_nc_gine.json e_8_2 || exit 1
gnn models/gnn/encoder/hyperparams_v8_nc.json data/models/v8/sage_autoencoder v_12_0 || exit 1
ensemble models/ensemble/ensemble_v8_nc.json e_8_0 || exit 1
ensemble models/ensemble/ensemble_v8_nc_replace.json e_8_1 || exit 1
log "all done"
