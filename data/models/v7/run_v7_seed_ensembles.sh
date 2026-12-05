#!/usr/bin/env bash
# Seed repeats of the v7 ensembles: the GNN members of seeds 43 and 44 with the same tabular members.
# e_6_6 / e_6_7 repeat e_6_0 (f4); e_7_2 / e_7_3 repeat e_7_0 (f5). New output directories only.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v7/pipeline_v7.log
log() { echo "[$(date "+%F %T")] v7 seeds: $*" >> "$LOG"; }
for pair in f4_s43:e_6_6 f4_s44:e_6_7 f5_s43:e_7_2 f5_s44:e_7_3; do
    name=${pair%%:*}; version=${pair##*:}
    [ -f "data/models/v7/ensemble/$version/result.json" ] && continue
    log "start: ensemble $version"
    if $PY -W ignore cli.py ensemble --config "models/ensemble/ensemble_v7_$name.json" \
        > "data/models/v7/ensemble/ensemble_$version.log" 2>&1; then log "done: ensemble $version"
    else log "FAILED: ensemble $version"; exit 1; fi
done
log "all done"
