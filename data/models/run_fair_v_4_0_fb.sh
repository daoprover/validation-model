#!/usr/bin/env bash
# Family-balanced retraining (v_4_0_fb) of the four GNNs, then the GraphSAGE family hold-out.
# GPU jobs run one after another; a failed step is logged and the next model runs.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/fair_v_4_0_fb.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
for name in sage:sage encoder:sage_autoencoder gcn:gcn gat:gat; do
    config=models/gnn/${name%%:*}/hyperparams.json
    out=data/models/${name##*:}
    for step in train-gat tune-threshold test-gat; do
        log "start: $out $step"
        if $PY -W ignore cli.py $step --hyperparams "$config" --verbose 1 > "$out/${step}_v_4_0_fb.log" 2>&1; then
            log "done: $out $step"
        else
            log "FAILED: $out $step (exit $?), see $out/${step}_v_4_0_fb.log"; break
        fi
    done
done
log "start: sage family-holdout"
if $PY -W ignore cli.py family-holdout --hyperparams models/gnn/sage/hyperparams.json --kind gnn > data/models/sage/family_holdout_v_4_0_fb.log 2>&1; then
    log "done: sage family-holdout"
else
    log "FAILED: sage family-holdout (exit $?)"
fi
log "all done"
