#!/usr/bin/env bash
# Waits for the local bitcoind REST interface, then scans the chain (to block 975359) for the
# label tables v3: new anomalies (data/external/extra_labels_v3.json) and labelled hard whites
# (data/external/hard_whites_v3.json). New graphs only; existing graphs are never touched.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v4/pipeline_v4.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
log "topup v4: waiting for bitcoind REST on 127.0.0.1:8332"
until curl -sf -m 10 http://127.0.0.1:8332/rest/chaininfo.json > /dev/null; do sleep 60; done
log "topup v4: bitcoind is up; start (log: data/assets/v2/scan_topup3/topup.log)"
$PY -W ignore cli.py topup-dataset --hyperparams models/gnn/sage/hyperparams_topup_v4.json \
    >> data/assets/v2/scan_topup3/topup.log 2>&1
status=$?
log "topup v4: done (exit $status)"
