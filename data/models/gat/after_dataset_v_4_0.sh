#!/usr/bin/env bash
# Waits for the given dataset job pids (top-up scan), then:
# community split over all graphs -> graph cache -> GAT training (v_4_0) -> test.
# Every step logs to data/models/gat/; a failed step stops the chain.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
OUT=data/models/gat
LOG=$OUT/pipeline_v_4_0.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
step() {  # step <name> <logfile> <command...>
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; else log "FAILED: $name (exit $?), see $file"; exit 1; fi
}

log "waiting for dataset jobs: pids $*"
for pid in "$@"; do
    while [ -e "/proc/$pid" ]; do sleep 120; done
done
for manifest in data/assets/v2/scan_topup/manifest.json; do  # provider whites: still running, its later graphs go to v_4_1
    if [ ! -f "$manifest" ]; then log "FAILED: $manifest missing, a dataset job did not finish; not training"; exit 1; fi
done
log "dataset jobs finished"

step "community split over all graphs" data/assets/v2/scan/split_all.log \
    $PY -W ignore dataset/split.py data/assets/v2/graphs data/assets/v2_ssd/graphs data/assets/v2/split_all \
        --seed 42 --link --workers 8 --strategy community
step "graph cache" $OUT/build_cache_v_4_0.log $PY -W ignore cli.py build-cache --verbose 1
step "GAT training" $OUT/train_v_4_0.log $PY -W ignore cli.py train-gat --verbose 1
step "GAT test" $OUT/test_v_4_0.log $PY -W ignore cli.py test-gat --verbose 2
log "all done"
