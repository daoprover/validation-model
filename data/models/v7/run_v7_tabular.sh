#!/usr/bin/env bash
# v7 stage: chain feature table -> two tabular members -> ensemble (= e_4_0 members + the two new ones).
# Usage: run_v7_tabular.sh degree|asof|activity
#   degree: f4, v_10_0/v_10_1, e_6_0; asof: f4a, v_10_2/v_10_3, e_6_1; activity: f5, v_11_0/v_11_1, e_7_0
# New output directories only (data/models/v7); nothing is moved, deleted or overwritten.
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
KIND=$1
case "$KIND" in
  degree) F=f4;  V0=v_10_0; V1=v_10_1; E=e_6_0; TABLE=chain_degree_v1.npz ;;
  asof)   F=f4a; V0=v_10_2; V1=v_10_3; E=e_6_1; TABLE=chain_asof_v1.npz ;;
  activity) F=f5; V0=v_11_0; V1=v_11_1; E=e_7_0; TABLE=chain_degree_v2.npz ;;
  *) echo "usage: $0 degree|asof|activity" >&2; exit 2 ;;
esac
LOG=data/models/v7/pipeline_v7.log
log() { echo "[$(date '+%F %T')] v7 $KIND: $*" >> "$LOG"; }
step() {
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
mkdir -p data/models/v7/tabular data/models/v7/ensemble
if [ ! -f "/mnt/mydrive/validation-model/v2/split_v4/chain_features/$TABLE" ]; then
    step "chain feature table $TABLE" "data/models/v7/build_chain_features_$KIND.log" \
        $PY -u -W ignore data/models/v7/build_chain_features.py "$KIND" || exit 1
fi
step "tabular $V0 (features $F, wide grid)" "data/models/v7/tabular/train_tabular_$V0.log" \
    $PY -W ignore cli.py train-tabular --hyperparams "models/tabular/hyperparams_v7_$F.json" || exit 1
step "tabular $V1 (features $F, family balance 0.25)" "data/models/v7/tabular/train_tabular_$V1.log" \
    $PY -W ignore cli.py train-tabular --hyperparams "models/tabular/hyperparams_v7_${F}_fb.json" || exit 1
step "ensemble $E" "data/models/v7/ensemble/ensemble_$E.log" \
    $PY -W ignore cli.py ensemble --config "models/ensemble/ensemble_v7_$F.json" || exit 1
log "all done"
