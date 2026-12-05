#!/usr/bin/env bash
# v5: feature set v3 (payer, amount-shape and cash-out features aimed at scams and theft) on
# split_v4 and cache_v4, nothing else changed, so v5 vs v4 isolates the features.
#   1. tabular v_8_0 (features v3) and v_8_1 (v3 + mild family balancing n^-0.25, selected by val AP)
#   2. SAGE+AE and GINE with graph features v3, seed 42 (v_8_0)          -> ensemble e_4_0
#   3. the same GNNs with seeds 43 and 44 (v_8_0_s43, v_8_0_s44)         -> ensembles e_4_1, e_4_2
# Seeds give the spread (mean and standard deviation) of the test metrics for the paper.
# New output directories only (data/models/v5); nothing is moved, deleted or overwritten.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v5/pipeline_v5.log
log() { echo "[$(date '+%F %T')] v5: $*" >> "$LOG"; }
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
pair() {  # pair <suffix> <version>: SAGE+AE and GINE, side by side when the GPU has room
    local s=$1 v=$2
    gnn "models/gnn/encoder/hyperparams_v5_f3$s.json" data/models/v5/sage_autoencoder "$v" &
    local sage=$!
    sleep 600  # let SAGE+AE load and reach its peak GPU memory
    if [ "$(gpu_free)" -gt 5000 ]; then
        log "GPU has $(gpu_free) MiB free: GINE $v trains alongside SAGE+AE $v"
    else
        log "GPU has $(gpu_free) MiB free: GINE $v waits for SAGE+AE $v"
        wait $sage
    fi
    gnn "models/gnn/gine/hyperparams_v5_f3$s.json" data/models/v5/gine "$v" &
    wait
}
ensemble() {  # ensemble <config> <version>
    mkdir -p data/models/v5/ensemble
    step "ensemble $2" "data/models/v5/ensemble/ensemble_$2.log" $PY -W ignore cli.py ensemble --config "$1"
}

log "waiting for /mnt/mydrive to be mounted"
until [ -d /mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42 ]; do sleep 60; done

mkdir -p data/models/v5/tabular
# Sequential: the first run computes the v3 feature table (tabular_v3.pkl), the second reuses it.
( step "tabular v_8_0 (features v3, wide grid)" data/models/v5/tabular/train_tabular_v_8_0.log \
      $PY -W ignore cli.py train-tabular --hyperparams models/tabular/hyperparams_v5_f3.json
  step "tabular v_8_1 (features v3, family balance 0.25)" data/models/v5/tabular/train_tabular_v_8_1.log \
      $PY -W ignore cli.py train-tabular --hyperparams models/tabular/hyperparams_v5_f3_fb.json ) &
tabular=$!

pair "" v_8_0
wait $tabular
ensemble models/ensemble/ensemble_v5.json e_4_0

pair _s43 v_8_0_s43
ensemble models/ensemble/ensemble_v5_s43.json e_4_1

pair _s44 v_8_0_s44
ensemble models/ensemble/ensemble_v5_s44.json e_4_2
log "all done"
