#!/usr/bin/env bash
# v4 seed 44 after the 09:08 oomd kill: SAGE+AE and GINE v_7_1_s44 resume from last.pt, one at a time
# (paired runs plus bitcoind triggered the memory-pressure kill), then ensemble e_3_2.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v4/pipeline_v4_seeds.log
log() { echo "[$(date '+%F %T')] v4-seeds: $*" >> "$LOG"; }
step() {
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
gnn() {
    local c=$1 o=$2 v=$3
    step "$o $v train (resumed)" "$o/train_${v}_resume1.log" $PY -W ignore cli.py train-gat --hyperparams "$c" --verbose 1 \
      && step "$o $v tune-threshold" "$o/tune_threshold_$v.log" $PY -W ignore cli.py tune-threshold --hyperparams "$c" \
      && step "$o $v test" "$o/test_$v.log" $PY -W ignore cli.py test-gat --hyperparams "$c" --verbose 1
}
log "seed 44 resumes sequentially (unit dao-v4-s44)"
gnn models/gnn/encoder/hyperparams_v4_f2_s44.json data/models/v4/sage_autoencoder v_7_1_s44
gnn models/gnn/gine/hyperparams_v4_f2_s44.json data/models/v4/gine v_7_1_s44
step "ensemble e_3_2" data/models/v4/ensemble/ensemble_e_3_2.log $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v4_s44.json
log "all done"
