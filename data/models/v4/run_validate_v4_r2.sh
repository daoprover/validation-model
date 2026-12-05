#!/usr/bin/env bash
# Restart of the top-up v4 validation (layers 1-2) after moving one stale empty
# 14ApfRHkSWPT8Tv222GCYa2R96UaqSaKx4.gexf.tmp (Nov 11, not a target of this top-up)
# from data/assets/v2/graphs to data/assets/v2/stale_tmp. Writes the same
# "validate v4: done, exit code" line that run_v4.sh waits for.
set -u
cd /home/sempai/Projects/validation-model
LOG=data/models/v4/pipeline_v4.log
PY=/home/sempai/miniconda3/envs/dao/bin/python
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
log "validate v4: restart r2 (log: data/models/v4/validate_topup_v4_r2.log)"
"$PY" -m index.validate_topup --hyperparams models/gnn/sage/hyperparams_topup_v4.json --workers 8 \
  >> data/models/v4/validate_topup_v4_r2.log 2>&1
log "validate v4: done, exit code $?"
