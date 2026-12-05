#!/usr/bin/env bash
# Validate top-up v4 once dao-topup-v4 has finished. Read-only; report in data/models/v4/.
# Layer 3 (electrs) runs only if electrs is up and synced; otherwise it is reported as skipped.
set -u
cd /home/sempai/Projects/validation-model
LOG=data/models/v4/pipeline_v4.log
PY=/home/sempai/miniconda3/envs/dao/bin/python
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "validate v4: waiting for dao-topup-v4 to finish"
while systemctl --user is-active --quiet dao-topup-v4; do sleep 60; done
if [ ! -f data/assets/v2/scan_topup3/manifest.json ]; then
  log "validate v4: no manifest.json, the top-up did not finish; not validating"
  exit 1
fi
log "validate v4: start (log: data/models/v4/validate_topup_v4.log)"
"$PY" -m index.validate_topup --hyperparams models/gnn/sage/hyperparams_topup_v4.json --workers 8 \
  >> data/models/v4/validate_topup_v4.log 2>&1
log "validate v4: done, exit code $?"
