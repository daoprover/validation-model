#!/usr/bin/env bash
# Split safety audit (evaluation/audit.py): v3 (with its prune map), then v2 for comparison.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/audit/audit.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
for v in v3 v2; do
    log "start: audit $v"
    $PY -W ignore cli.py audit-split --hyperparams models/gnn/sage/hyperparams_$v.json \
        --output data/models/audit/split_${v}_audit.json --workers 4 > data/models/audit/audit_$v.log 2>&1
    log "done: audit $v (exit $?)"
done
