#!/usr/bin/env bash
# Trains GraphSAGE, GCN and GraphSAGE+autoencoder one after another on the v_4_0 split,
# each: train -> tune-threshold (validation) -> test. A failed model is logged and the next one runs.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/baselines_v_4_0.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
for name in sage:sage gcn:gcn encoder:sage_autoencoder; do
    config=models/gnn/${name%%:*}/hyperparams.json
    out=data/models/${name##*:}
    mkdir -p "$out"
    ok=1
    for step in train-gat tune-threshold test-gat; do
        log "start: $out $step"
        if $PY -W ignore cli.py $step --hyperparams "$config" --verbose 1 > "$out/${step}_v_4_0.log" 2>&1; then
            log "done: $out $step"
        else
            log "FAILED: $out $step (exit $?), see $out/${step}_v_4_0.log"; ok=0; break
        fi
    done
done
log "all done"
