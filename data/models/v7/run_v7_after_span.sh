#!/usr/bin/env bash
# After the span pass: wait for the as-of ablation (unit v7-chain-asof), validate the as-of features,
# train the as-of tabular members and ensemble e_6_1, then continue the GNN stage (SAGE+AE v_10_0).
# Each part is restartable; nothing is overwritten.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v7/pipeline_v7.log
log() { echo "[$(date '+%F %T')] v7 after-span: $*" >> "$LOG"; }
log "waiting for the as-of ablation"
until [ -f data/models/v7/ablation_chain_asof.json ] && grep -q '"asof_time"' data/models/v7/ablation_chain_asof.json; do
    if ! systemctl --user is-active -q v7-chain-asof && ! systemctl --user is-active -q v7-chain-span; then
        grep -q '"asof_time"' data/models/v7/ablation_chain_asof.json 2>/dev/null || { log "FAILED: as-of ablation did not finish"; break; }
    fi
    sleep 60
done
if grep -q '"asof_time"' data/models/v7/ablation_chain_asof.json 2>/dev/null; then
    log "as-of ablation done"
    $PY -u -W ignore data/models/v7/validate_chain_degree.py > data/models/v7/validate_chain_degree_span.log 2>&1 \
        && log "data-flow validation with span: OK" || log "FAILED: data-flow validation with span, see validate_chain_degree_span.log"
    [ -f data/models/v7/validate_degree_model_asof.json ] || bash data/models/v7/run_validate_degree_model.sh asof \
        && log "as-of model validation done" || log "FAILED: as-of model validation"
    [ -f data/models/v7/ensemble/e_6_1/result.json ] || bash data/models/v7/run_v7_tabular.sh asof
fi
exec bash data/models/v7/run_v7_gnn.sh
