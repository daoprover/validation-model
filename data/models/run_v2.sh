#!/usr/bin/env bash
# v2 dataset and models: wait for bitcoind -> top-up scan (new labels + era-matched whites) -> transaction JSON
# -> community split (split_v2) -> cache -> tabular -> [wait for the v_4_0_fb GPU queue] -> GNNs -> hold-outs.
# Weights: data/models/v2/<model>/v_5_0. A failed dataset step stops the chain; a failed model is skipped.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v2/pipeline_v2.log
mkdir -p data/models/v2
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
step() {  # step <name> <logfile> <command...>
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
log "waiting for bitcoind REST at block >= 975359"
until [ "$(curl -s http://127.0.0.1:8332/rest/chaininfo.json | $PY -c 'import json,sys;print(int(json.load(sys.stdin)["blocks"]>=975359))' 2>/dev/null)" = 1 ]; do sleep 60; done
log "bitcoind ready"
SAGE=models/gnn/sage/hyperparams_v2.json
step "top-up scan v2" data/assets/v2/scan_topup2/topup.log $PY -W ignore cli.py topup-dataset --hyperparams $SAGE --end-block 975359 --verbose 1 || exit 1
step "transaction JSON" data/external/export_label_transactions.log $PY -W ignore cli.py export-label-transactions --hyperparams $SAGE || true
step "community split v2" data/assets/v2/scan_topup2/split_v2.log $PY -W ignore dataset/split.py data/assets/v2/graphs data/assets/v2_ssd/graphs data/assets/v2/split_v2 --seed 42 --link --workers 8 --strategy community || exit 1
step "graph cache v2" data/models/v2/build_cache.log $PY -W ignore cli.py build-cache --hyperparams $SAGE --verbose 1 || exit 1
mkdir -p data/models/v2/tabular
step "tabular v2" data/models/v2/tabular/train_tabular_v_5_0.log $PY -W ignore cli.py train-tabular --hyperparams models/tabular/hyperparams_v2.json &
TAB=$!
while [ -e /proc/15688 ]; do sleep 60; done
log "v_4_0_fb GPU queue finished"
for name in sage:sage encoder:sage_autoencoder gcn:gcn gat:gat; do
    config=models/gnn/${name%%:*}/hyperparams_v2.json
    out=data/models/v2/${name##*:}; mkdir -p "$out"
    step "$out train" "$out/train_v_5_0.log" $PY -W ignore cli.py train-gat --hyperparams "$config" --verbose 1 \
      && step "$out tune-threshold" "$out/tune_threshold_v_5_0.log" $PY -W ignore cli.py tune-threshold --hyperparams "$config" \
      && step "$out test" "$out/test_v_5_0.log" $PY -W ignore cli.py test-gat --hyperparams "$config" --verbose 1
done
wait $TAB
step "tabular v2 hold-out" data/models/v2/tabular/family_holdout_v_5_0.log $PY -W ignore cli.py family-holdout --hyperparams models/tabular/hyperparams_v2.json --kind tabular
step "sage v2 hold-out" data/models/v2/sage/family_holdout_v_5_0.log $PY -W ignore cli.py family-holdout --hyperparams $SAGE --kind gnn
log "all done"
