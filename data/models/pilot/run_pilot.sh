#!/usr/bin/env bash
# Deeper-graph pilot: hop1 baseline now; then (once bitcoind REST answers) count -> collect -> build,
# cache, and hop1.5 / hop2 training. Results: data/models/pilot/sage_autoencoder/pilot_<version>.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/pilot/pilot.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
step() {  # step <name> <logfile> <command...>
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
model() {  # model <version>
    local c=models/pilot/hyperparams_$1.json o=data/models/pilot
    step "$1 train" $o/train_$1.log $PY -W ignore cli.py train-gat --hyperparams $c --verbose 1 \
      && step "$1 tune-threshold" $o/tune_threshold_$1.log $PY -W ignore cli.py tune-threshold --hyperparams $c \
      && step "$1 test" $o/test_$1.log $PY -W ignore cli.py test-gat --hyperparams $c --verbose 1
}
model hop1
log "waiting for bitcoind REST (start it with: sudo systemctl start bitcoind)"
until curl -sf http://127.0.0.1:8332/rest/chaininfo.json > /dev/null; do sleep 60; done
log "bitcoind ready"
step "pilot count+collect+build" data/models/pilot/pilot_scan.log $PY -W ignore cli.py pilot count collect build || exit 1
step "cache hop15" data/models/pilot/cache_hop15.log $PY -W ignore cli.py build-cache --hyperparams models/pilot/hyperparams_hop15.json --verbose 1 || exit 1
step "cache hop2" data/models/pilot/cache_hop2.log $PY -W ignore cli.py build-cache --hyperparams models/pilot/hyperparams_hop2.json --verbose 1 || exit 1
model hop15
model hop2
log "all done"
