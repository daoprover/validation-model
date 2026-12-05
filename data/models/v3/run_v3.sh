#!/usr/bin/env bash
# Models v2 (graph features in the readout, GINE, AP monitor, F0.5 threshold) on the balanced split_v3.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v3/pipeline_v3.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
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
log "start run_v3.sh"
step "cache v3 (pruned train records)" data/models/v3/build_cache.log $PY -W ignore cli.py build-cache --hyperparams models/gnn/sage/hyperparams_v3.json --verbose 1 || exit 1
mkdir -p data/models/v3/tabular
step "tabular v3" data/models/v3/tabular/train_tabular_v_6_0.log $PY -W ignore cli.py train-tabular --hyperparams models/tabular/hyperparams_v3.json
gnn models/gnn/encoder/hyperparams_v3.json data/models/v3/sage_autoencoder v_6_0
gnn models/gnn/gine/hyperparams_v3.json data/models/v3/gine v_6_0
gnn models/gnn/sage/hyperparams_v3.json data/models/v3/sage v_6_0
mkdir -p data/models/v3/ensemble
step "ensemble e_1_0" data/models/v3/ensemble/ensemble_e_1_0.log $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v3.json
gnn models/gnn/encoder/hyperparams_v3_plain.json data/models/v3/sage_autoencoder v_6_0_plain
log "all done"
