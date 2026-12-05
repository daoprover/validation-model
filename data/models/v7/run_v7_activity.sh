#!/usr/bin/env bash
# v7 feature set v5 (tip degree + activity rate, lifetime, receive share):
# model-side validation -> table chain_degree_v2.npz -> tabular v_11_0 / v_11_1 -> ensembles e_7_0, e_7_1.
# New output directories only; nothing is moved, deleted or overwritten.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v7/pipeline_v7.log
log() { echo "[$(date '+%F %T')] v7 activity: $*" >> "$LOG"; }
log "start: model-side validation"
if bash data/models/v7/run_validate_degree_model.sh activity; then log "done: model-side validation"
else log "FAILED: model-side validation"; exit 1; fi
bash data/models/v7/run_v7_tabular.sh activity || exit 1
log "start: ensemble e_7_1 (log: data/models/v7/ensemble/ensemble_e_7_1.log)"
if $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v7_f5_replace.json \
    > data/models/v7/ensemble/ensemble_e_7_1.log 2>&1; then log "done: ensemble e_7_1"
else log "FAILED: ensemble e_7_1"; exit 1; fi
log "all done"
