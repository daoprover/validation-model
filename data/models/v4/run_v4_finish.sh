#!/usr/bin/env bash
# Finish v4 after the reboot of 2026-11-16 19:33 stopped SAGE+AE v_7_1 in epoch 48.
# Waits until the data disk is mounted at /mnt/mydrive again, resumes SAGE+AE training from
# its last.pt (training.resume=true), then tune-threshold, test, and ensemble e_3_0.
# New log files only; nothing is moved or deleted.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v4/pipeline_v4.log
O=data/models/v4/sage_autoencoder
C=models/gnn/encoder/hyperparams_v4_f2.json
log() { echo "[$(date '+%F %T')] v4: $*" >> "$LOG"; }
step() {  # step <name> <logfile> <command...>
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}

log "finish after reboot: waiting for /mnt/mydrive to be mounted"
until [ -d /mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42 ]; do sleep 60; done
log "finish after reboot: /mnt/mydrive is mounted"

step "$O v_7_1 train (resume from last.pt)" "$O/train_v_7_1_resume.log" \
    $PY -W ignore cli.py train-gat --hyperparams "$C" --verbose 1 || exit 1
step "$O v_7_1 tune-threshold" "$O/tune_threshold_v_7_1.log" \
    $PY -W ignore cli.py tune-threshold --hyperparams "$C" || exit 1
step "$O v_7_1 test" "$O/test_v_7_1.log" \
    $PY -W ignore cli.py test-gat --hyperparams "$C" --verbose 1 || exit 1

mkdir -p data/models/v4/ensemble
step "ensemble e_3_0" data/models/v4/ensemble/ensemble_e_3_0.log \
    $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v4.json || exit 1
log "all done"
