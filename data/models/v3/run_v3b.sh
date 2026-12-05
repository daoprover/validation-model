#!/usr/bin/env bash
# split_v3, feature set v2: SAGE+AE and GINE train side by side on the GPU, then the ensemble
# (with both tabular models). Replaces the rest of run_v3.sh / run_v3_wave2.sh.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v3/pipeline_v3.log
log() { echo "[$(date '+%F %T')] v3b: $*" >> "$LOG"; }
step() {
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
gnn() {
    local c=$1 o=$2 v=$3; mkdir -p "$o"
    step "$o $v train" "$o/train_$v.log" $PY -W ignore cli.py train-gat --hyperparams "$c" --verbose 1 \
      && step "$o $v tune-threshold" "$o/tune_threshold_$v.log" $PY -W ignore cli.py tune-threshold --hyperparams "$c" \
      && step "$o $v test" "$o/test_$v.log" $PY -W ignore cli.py test-gat --hyperparams "$c" --verbose 1
}
gnn models/gnn/encoder/hyperparams_v3_f2.json data/models/v3/sage_autoencoder v_6_1 &
sleep 300  # let the first one load its datasets before the second one starts
gnn models/gnn/gine/hyperparams_v3_f2.json data/models/v3/gine v_6_1 &
wait
mkdir -p data/models/v3/ensemble
step "ensemble e_2_0" data/models/v3/ensemble/ensemble_e_2_0.log $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v3_wave2.json
log "all done"
