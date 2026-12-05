#!/usr/bin/env bash
# v7 GNN stage: GINE and SAGE+AE with graph features v4 (v3 + chain-wide counterparty degree),
# one at a time, then ensembles e_6_3 (f4 GNNs + f4 tabular) and e_6_4 (f4 and f3 GNNs + f4 tabular).
# Restartable: a finished step is skipped (final.pt / threshold.jsonl / test.jsonl / result.json),
# an interrupted training resumes from last.pt (training.resume). New output dirs only.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v7/pipeline_v7.log
log() { echo "[$(date '+%F %T')] v7 gnn: $*" >> "$LOG"; }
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
    [ -f "data/models/v7/ensemble/$2/result.json" ] && return 0
    step "ensemble $2" "data/models/v7/ensemble/ensemble_$2.log" $PY -W ignore cli.py ensemble --config "$1"
}
log "waiting for /mnt/mydrive to be mounted"
until [ -f /mnt/mydrive/validation-model/v2/split_v4/chain_features/chain_degree_v1.npz ]; do sleep 60; done
gnn models/gnn/gine/hyperparams_v7_f4.json data/models/v7/gine v_10_0 || exit 1
gnn models/gnn/encoder/hyperparams_v7_f4.json data/models/v7/sage_autoencoder v_10_0 || exit 1
ensemble models/ensemble/ensemble_v7_f4_gnn.json e_6_3 || exit 1
ensemble models/ensemble/ensemble_v7_f4_gnn_all.json e_6_4 || exit 1
log "all done"
