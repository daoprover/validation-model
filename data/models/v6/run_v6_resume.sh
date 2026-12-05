#!/usr/bin/env bash
# Resume after systemd-oomd killed dao-v6 (18:04, v6 GNN pair at epoch 2) and dao-v4-seeds
# (09:08, seed-44 GNN pair at epoch 15) under memory pressure. The GNNs now train ONE AT A TIME
# (paired on split_v6 they thrashed: 3.8 steps/s each). Each run resumes from its last.pt
# (training.resume=true); restart logs go to new *_resume1.log files.
#   v6: SAGE+AE v_9_0 -> GINE v_9_0 -> ensemble e_5_0
#   v4: SAGE+AE v_7_1_s44 -> GINE v_7_1_s44 -> ensemble e_3_2
set -u
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/v6/pipeline_v6.log
log() { echo "[$(date '+%F %T')] v6-resume: $*" >> "$LOG"; }
step() {  # step <name> <logfile> <command...>
    local name=$1 file=$2; shift 2
    log "start: $name (log: $file)"
    if "$@" > "$file" 2>&1; then log "done: $name"; return 0; else log "FAILED: $name (exit $?), see $file"; return 1; fi
}
gnn() {  # gnn <config> <outdir> <version>
    local c=$1 o=$2 v=$3
    step "$o $v train (resumed)" "$o/train_${v}_resume1.log" $PY -W ignore cli.py train-gat --hyperparams "$c" --verbose 1 \
      && step "$o $v tune-threshold" "$o/tune_threshold_$v.log" $PY -W ignore cli.py tune-threshold --hyperparams "$c" \
      && step "$o $v test" "$o/test_$v.log" $PY -W ignore cli.py test-gat --hyperparams "$c" --verbose 1
}
log "restart after the oomd kills (dao-v6 18:04, dao-v4-seeds 09:08); GNNs sequential from now on"
echo "[$(date '+%F %T')] v4-seeds: oomd kill at 09:08; seed-44 runs resume sequentially in dao-v6-resume (log data/models/v6/pipeline_v6.log)" >> data/models/v4/pipeline_v4_seeds.log
gnn models/gnn/encoder/hyperparams_v6_f3.json data/models/v6/sage_autoencoder v_9_0
gnn models/gnn/gine/hyperparams_v6_f3.json data/models/v6/gine v_9_0
step "ensemble e_5_0" data/models/v6/ensemble/ensemble_e_5_0.log $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v6.json
gnn models/gnn/encoder/hyperparams_v4_f2_s44.json data/models/v4/sage_autoencoder v_7_1_s44
gnn models/gnn/gine/hyperparams_v4_f2_s44.json data/models/v4/gine v_7_1_s44
step "ensemble e_3_2" data/models/v4/ensemble/ensemble_e_3_2.log $PY -W ignore cli.py ensemble --config models/ensemble/ensemble_v4_s44.json
log "all done"
