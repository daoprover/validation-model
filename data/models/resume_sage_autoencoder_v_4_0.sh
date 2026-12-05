#!/usr/bin/env bash
# Resumes GraphSAGE+autoencoder v_4_0 from last.pt (stopped at epoch 2 when the machine went down), then tunes and tests.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/baselines_v_4_0.log
out=data/models/sage_autoencoder
config=models/gnn/encoder/hyperparams.json
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
for step in train-gat tune-threshold test-gat; do
    file="$out/${step}_v_4_0.log"; [ "$step" = train-gat ] && file="$out/train-gat_v_4_0_resume.log"
    log "start: $out $step"
    if $PY -W ignore cli.py $step --hyperparams "$config" --verbose 1 > "$file" 2>&1; then
        log "done: $out $step"
    else
        log "FAILED: $out $step (exit $?), see $file"; exit 1
    fi
done
log "all done"
