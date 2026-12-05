#!/usr/bin/env bash
# v6 step 1: top-up scan for the train-only augmentation (co-spend labels + capped busy anomalies).
# Waits until bitcoind answers on REST, then runs cli.py topup-dataset with a new checkpoint dir
# (data/assets/v2/scan_topup4). Existing graphs are never touched; new ones go to raw_dataset.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v6/pipeline_v6.log
log() { echo "[$(date '+%F %T')] v6-topup: $*" >> "$LOG"; }
log "waiting for bitcoind REST"
until curl -sf -o /dev/null --max-time 10 http://127.0.0.1:8332/rest/chaininfo.json; do sleep 60; done
log "bitcoind up; start topup (log: data/models/v6/topup_v6.log)"
if nice -n 10 $PY -W ignore cli.py topup-dataset --hyperparams models/gnn/sage/hyperparams_topup_v6.json \
     --workers 8 --verbose 1 > data/models/v6/topup_v6.log 2>&1; then
    log "done: topup"
else
    log "FAILED: topup (exit $?), see data/models/v6/topup_v6.log"; exit 1
fi
