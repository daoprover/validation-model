#!/usr/bin/env bash
# Control run for dataset v2: SAGE without family balancing (v_5_0_nofb), run after run_v2.sh finishes.
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v2/pipeline_v2.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
while [ -e /proc/30183 ]; do sleep 60; done
C=models/gnn/sage/hyperparams_v2_nofb.json; O=data/models/v2/sage
log "start: sage v_5_0_nofb control"
$PY -W ignore cli.py train-gat --hyperparams $C --verbose 1 > $O/train_v_5_0_nofb.log 2>&1 \
 && $PY -W ignore cli.py tune-threshold --hyperparams $C > $O/tune_threshold_v_5_0_nofb.log 2>&1 \
 && $PY -W ignore cli.py test-gat --hyperparams $C --verbose 1 > $O/test_v_5_0_nofb.log 2>&1 \
 && log "done: sage v_5_0_nofb control" || log "FAILED: sage v_5_0_nofb control"
