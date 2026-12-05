#!/usr/bin/env bash
# v8 chain after the node naming pass (node_chain_index.py, unit v8-node-chain):
# node chain table -> data-flow validation -> GNN stage (run_v8_gnn.sh). Restartable.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v8/pipeline_v8.log
OUT=/mnt/mydrive/validation-model/v2/split_v4/chain_features
log() { echo "[$(date '+%F %T')] v8 after-index: $*" >> "$LOG"; }
log "waiting for the node naming pass"
until grep -qs "all done:" data/models/v8/node_chain_index_*.log; do
    if ! systemctl --user is-active -q v8-node-chain; then
        grep -qs "all done:" data/models/v8/node_chain_index_*.log && break
        log "FAILED: the node naming pass stopped before finishing; restart unit v8-node-chain, then this one"; exit 1
    fi
    sleep 60
done
log "node naming pass done"
if [ ! -f "$OUT/node_chain_v1.npy" ]; then
    log "start: node chain table (log: data/models/v8/build_node_chain_features.log)"
    if $PY -u -W ignore data/models/v8/build_node_chain_features.py >> data/models/v8/build_node_chain_features.log 2>&1
    then log "done: node chain table"; else log "FAILED: node chain table"; exit 1; fi
fi
if ! grep -qs "RESULT: OK" data/models/v8/validate_node_chain.log; then
    log "start: data-flow validation (log: data/models/v8/validate_node_chain.log)"
    if $PY -u -W ignore data/models/v8/validate_node_chain.py > data/models/v8/validate_node_chain.log 2>&1
    then log "done: data-flow validation OK"; else log "FAILED: data-flow validation, see data/models/v8/validate_node_chain.log"; exit 1; fi
fi
exec bash data/models/v8/run_v8_gnn.sh
