#!/usr/bin/env bash
# Resume of run_v2.sh after the 16:09 interruption: dataset, cache and tabular v2 are done.
# GNN runs resume from last.pt (training.resume=true). Logs get a _r1 suffix so the first logs are kept.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v2/pipeline_v2.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
step() {  # step <name> <logfile> <command...>
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
log "resume after oomd kill (run_v2_resume2.sh, num_workers 4)"
SAGE=models/gnn/sage/hyperparams_v2.json
for name in encoder:sage_autoencoder gcn:gcn gat:gat; do
    config=models/gnn/${name%%:*}/hyperparams_v2.json
    out=data/models/v2/${name##*:}; mkdir -p "$out"
    step "$out train" "$out/train_v_5_0_r2.log" $PY -W ignore cli.py train-gat --hyperparams "$config" --verbose 1 \
      && step "$out tune-threshold" "$out/tune_threshold_v_5_0_r2.log" $PY -W ignore cli.py tune-threshold --hyperparams "$config" \
      && step "$out test" "$out/test_v_5_0_r2.log" $PY -W ignore cli.py test-gat --hyperparams "$config" --verbose 1
done
step "tabular v2 hold-out" data/models/v2/tabular/family_holdout_v_5_0_r2.log $PY -W ignore cli.py family-holdout --hyperparams models/tabular/hyperparams_v2.json --kind tabular
step "sage v2 hold-out" data/models/v2/sage/family_holdout_v_5_0_r2.log $PY -W ignore cli.py family-holdout --hyperparams $SAGE --kind gnn
C=models/gnn/sage/hyperparams_v2_nofb.json; O=data/models/v2/sage
step "sage v_5_0_nofb train" $O/train_v_5_0_nofb_r2.log $PY -W ignore cli.py train-gat --hyperparams $C --verbose 1 \
  && step "sage v_5_0_nofb tune-threshold" $O/tune_threshold_v_5_0_nofb_r2.log $PY -W ignore cli.py tune-threshold --hyperparams $C \
  && step "sage v_5_0_nofb test" $O/test_v_5_0_nofb_r2.log $PY -W ignore cli.py test-gat --hyperparams $C --verbose 1
log "all done"
