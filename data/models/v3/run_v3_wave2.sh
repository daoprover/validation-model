#!/usr/bin/env bash
# Second wave on split_v3: feature set v2 (wallet, counterparty, timing, amount features) for the
# tabular model (wide grid, CPU, as soon as the pruned cache exists) and, once run_v3.sh is done with
# the GPU, for SAGE+AE and GINE; then the ensemble of everything.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v3/pipeline_v3.log
log() { echo "[$(date '+%F %T')] wave2: $*" >> "$LOG"; }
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
log "waiting for the pruned cache"
until grep -q "done: cache v3" "$LOG"; do
    if grep -q "FAILED: cache v3" "$LOG"; then log "cache failed, stopping"; exit 1; fi
    sleep 60
done
step "tabular v_6_1 (features v2, wide grid)" data/models/v3/tabular/train_tabular_v_6_1.log \
    $PY -W ignore cli.py train-tabular --hyperparams models/tabular/hyperparams_v3_f2.json
log "waiting for run_v3.sh to free the GPU"
while systemctl --user is-active -q dao-v3; do sleep 120; done
gnn models/gnn/encoder/hyperparams_v3_f2.json data/models/v3/sage_autoencoder v_6_1
gnn models/gnn/gine/hyperparams_v3_f2.json data/models/v3/gine v_6_1
step "ensemble e_2_0" data/models/v3/ensemble/ensemble_e_2_0.log $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v3_wave2.json
log "all done"
