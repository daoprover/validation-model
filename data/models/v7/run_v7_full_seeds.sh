#!/usr/bin/env bash
# Full seed repeats (43, 44) of the stacked ensembles: every tabular member is retrained with the
# seed (the GNN members of seeds 43/44 exist since v5), then the ensembles are rebuilt:
#   v5: e_4_6 / e_4_7, f4: e_6_8 / e_6_9, f5: e_7_4 / e_7_5.
# New versions and output directories only; finished steps are skipped on restart.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
export OMP_NUM_THREADS=6   # leave cores to the running GNN training
LOG=data/models/v7/pipeline_v7.log
log() { echo "[$(date '+%F %T')] v7 full-seeds: $*" >> "$LOG"; }
mkdir -p data/models/v7/seed_logs
for seed in 43 44; do
    for pair in v5_f3:data/models/v5/tabular/v_8_0 v5_f3_fb:data/models/v5/tabular/v_8_1 v4:data/models/v4/tabular/v_7_0 \
                v7_f4:data/models/v7/tabular/v_10_0 v7_f4_fb:data/models/v7/tabular/v_10_1 \
                v7_f5:data/models/v7/tabular/v_11_0 v7_f5_fb:data/models/v7/tabular/v_11_1; do
        name=${pair%%:*}; run=${pair##*:}_s$seed
        [ -f "$run/result.json" ] && continue
        log "start: tabular $run"
        if $PY -W ignore cli.py train-tabular --hyperparams "models/tabular/hyperparams_${name}_s$seed.json" \
            > "data/models/v7/seed_logs/train_tabular_${name}_s$seed.log" 2>&1; then log "done: tabular $run"
        else log "FAILED: tabular $run"; exit 1; fi
    done
    for pair in v5:data/models/v5/ensemble/e_4_ v7_f4:data/models/v7/ensemble/e_6_ v7_f5:data/models/v7/ensemble/e_7_; do
        name=${pair%%:*}
        case "$name:$seed" in
            v5:43) version=e_4_6 ;; v5:44) version=e_4_7 ;;
            v7_f4:43) version=e_6_8 ;; v7_f4:44) version=e_6_9 ;;
            v7_f5:43) version=e_7_4 ;; v7_f5:44) version=e_7_5 ;;
        esac
        dir=$(dirname "${pair##*:}")
        [ -f "$dir/$version/result.json" ] && continue
        log "start: ensemble $version"
        if $PY -W ignore cli.py ensemble --config "models/ensemble/ensemble_${name}_full_s$seed.json" \
            > "data/models/v7/seed_logs/ensemble_$version.log" 2>&1; then log "done: ensemble $version"
        else log "FAILED: ensemble $version"; exit 1; fi
    done
done
log "all done"
