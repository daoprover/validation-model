#!/usr/bin/env bash
# v5 follow-up 2: GINE f3 with the same mild family balancing (n^-0.25, best epoch by val AP),
# trained alongside the family-balanced SAGE+AE (dao-v5-fb), which leaves ~6 GB of GPU free.
# Then ensemble e_4_4 = e_4_3 with both GNNs family-balanced. New output dirs only.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v5/pipeline_v5.log
O=data/models/v5/gine
C=models/gnn/gine/hyperparams_v5_f3_fb.json
log() { echo "[$(date '+%F %T')] v5-fb2: $*" >> "$LOG"; }
step() {  # step <name> <logfile> <command...>
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
until [ -d /mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42 ]; do sleep 60; done
step "$O v_8_2 train (family balance 0.25)" "$O/train_v_8_2.log" $PY -W ignore cli.py train-gat --hyperparams "$C" --verbose 1 || exit 1
step "$O v_8_2 tune-threshold" "$O/tune_threshold_v_8_2.log" $PY -W ignore cli.py tune-threshold --hyperparams "$C" || exit 1
step "$O v_8_2 test" "$O/test_v_8_2.log" $PY -W ignore cli.py test-gat --hyperparams "$C" --verbose 1 || exit 1
log "waiting for dao-v5-fb (SAGE+AE v_8_2) before ensemble e_4_4"
while systemctl --user is-active --quiet dao-v5-fb; do sleep 120; done
[ -f data/models/v5/sage_autoencoder/v_8_2/scores_test.npz ] || { log "FAILED: SAGE+AE v_8_2 has no test scores, ensemble e_4_4 skipped"; exit 1; }
step "ensemble e_4_4" data/models/v5/ensemble/ensemble_e_4_4.log $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v5_fb2.json || exit 1
log "all done"
