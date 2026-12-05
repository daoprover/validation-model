#!/usr/bin/env bash
# v5 follow-up: SAGE+AE f3 with mild family balancing (n^-0.25, best epoch still by val AP),
# because the same weighting gave tabular v_8_1 the best macro family AP (0.170) and the
# fewest false alarms (0.64%) at unchanged AP. Waits for dao-v5 (the seed runs) to finish.
# Then ensemble e_4_3 = e_4_0 with the family-balanced SAGE+AE. New output dirs only.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v5/pipeline_v5.log
O=data/models/v5/sage_autoencoder
C=models/gnn/encoder/hyperparams_v5_f3_fb.json
log() { echo "[$(date '+%F %T')] v5-fb: $*" >> "$LOG"; }
step() {  # step <name> <logfile> <command...>
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
log "waiting for dao-v5 (seed runs) to finish"
while systemctl --user is-active --quiet dao-v5; do sleep 120; done
until [ -d /mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42 ]; do sleep 60; done
step "$O v_8_2 train (family balance 0.25)" "$O/train_v_8_2.log" $PY -W ignore cli.py train-gat --hyperparams "$C" --verbose 1 || exit 1
step "$O v_8_2 tune-threshold" "$O/tune_threshold_v_8_2.log" $PY -W ignore cli.py tune-threshold --hyperparams "$C" || exit 1
step "$O v_8_2 test" "$O/test_v_8_2.log" $PY -W ignore cli.py test-gat --hyperparams "$C" --verbose 1 || exit 1
step "ensemble e_4_3" data/models/v5/ensemble/ensemble_e_4_3.log $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v5_fb.json || exit 1
log "all done"
