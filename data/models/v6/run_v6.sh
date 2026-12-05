#!/usr/bin/env bash
# v6: the v5 setup (features v3, SAGE+AE + GINE + 3 tabular members, stacked) trained on split_v6:
# split_v4 train + co-spend neighbours of weak-category train anomalies + capped busy anomalies.
# valid/test are split_v4's, so e_5_0 compares directly with e_4_0 (v5). Starts after the
# top-up (dao-v6-topup). New output dirs only (split_v6, data/models/v6); nothing is overwritten.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v6/pipeline_v6.log
O=data/models/v6
log() { echo "[$(date '+%F %T')] v6: $*" >> "$LOG"; }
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

log "waiting for the top-up (dao-v6-topup)"
until grep -q "v6-topup: done: topup" "$LOG"; do
    grep -q "v6-topup: FAILED" "$LOG" && { log "top-up failed; v6 not started"; exit 1; }
    sleep 120
done
mkdir -p $O/tabular $O/sage_autoencoder $O/gine $O/ensemble data/models/audit
step "build split_v6" $O/build_split_v6.log nice -n 5 $PY -W ignore data/models/v6/build_split_v6.py || exit 1
step "graph cache for split_v6" $O/build_cache_v6.log \
    $PY -W ignore cli.py build-cache --hyperparams models/gnn/encoder/hyperparams_v6_f3.json || exit 1
step "split_v6 audit (no address scan)" data/models/audit/audit_v6_noaddr.log \
    $PY -W ignore cli.py audit-split --hyperparams models/gnn/encoder/hyperparams_v6_f3.json \
    --output data/models/audit/split_v6_audit_noaddr.json --no-addresses || { log "split_v6 not safe; stopping"; exit 1; }

( step "tabular v_9_0 (features v3)" $O/tabular/train_tabular_v_9_0.log \
      $PY -W ignore cli.py train-tabular --hyperparams models/tabular/hyperparams_v6_f3.json
  step "tabular v_9_1 (features v3, family balance 0.25)" $O/tabular/train_tabular_v_9_1.log \
      $PY -W ignore cli.py train-tabular --hyperparams models/tabular/hyperparams_v6_f3_fb.json
  step "tabular v_9_2 (features v1)" $O/tabular/train_tabular_v_9_2.log \
      $PY -W ignore cli.py train-tabular --hyperparams models/tabular/hyperparams_v6.json ) &
tabular=$!

log "waiting for the GPU (dao-v4-seeds)"
while systemctl --user is-active --quiet dao-v4-seeds; do sleep 120; done
gnn models/gnn/encoder/hyperparams_v6_f3.json $O/sage_autoencoder v_9_0 &
sage=$!
sleep 600
if [ "$(gpu_free)" -gt 5000 ]; then
    log "GPU has $(gpu_free) MiB free: GINE v_9_0 trains alongside SAGE+AE v_9_0"
else
    log "GPU has $(gpu_free) MiB free: GINE v_9_0 waits for SAGE+AE v_9_0"
    wait $sage
fi
gnn models/gnn/gine/hyperparams_v6_f3.json $O/gine v_9_0 &
wait
step "ensemble e_5_0" $O/ensemble/ensemble_e_5_0.log $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v6.json || exit 1
log "all done"
