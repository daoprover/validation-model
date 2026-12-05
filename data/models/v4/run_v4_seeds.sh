#!/usr/bin/env bash
# v4 seed repeats: SAGE+AE and GINE v4 (graph features v2) with seeds 43 and 44, so the v4-v5
# comparison has error bars on both sides (v5 ensemble AP 0.8245 +- 0.0003 over 3 seeds vs
# v4 e_3_0 0.826 from one seed). Same split, cache and tabular members as e_3_0.
#   seed 43: v_7_1_s43 -> ensemble e_3_1;  seed 44: v_7_1_s44 -> ensemble e_3_2
# The two GNNs of a seed train side by side (the v5 family-balanced pair fitted on the GPU).
# New version dirs only; nothing is moved, deleted or overwritten.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v4/pipeline_v4_seeds.log
log() { echo "[$(date '+%F %T')] v4-seeds: $*" >> "$LOG"; }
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
seed() {  # seed <s> <ensemble index>
    local s=$1 i=$2
    gnn "models/gnn/encoder/hyperparams_v4_f2_s$s.json" data/models/v4/sage_autoencoder "v_7_1_s$s" &
    sleep 180
    gnn "models/gnn/gine/hyperparams_v4_f2_s$s.json" data/models/v4/gine "v_7_1_s$s" &
    wait
    step "ensemble e_3_$i" "data/models/v4/ensemble/ensemble_e_3_$i.log" \
        $PY -W ignore cli.py ensemble --config "models/ensemble/ensemble_v4_s$s.json"
}
until [ -d /mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42 ]; do sleep 60; done
seed 43 1
seed 44 2
log "all done"
