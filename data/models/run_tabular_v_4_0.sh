#!/usr/bin/env bash
# CPU queue: plain tabular baseline (already running), family-balanced tabular, tabular family hold-out.
cd /home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
LOG=data/models/tabular/queue.log
while [ -e /proc/15766 ]; do sleep 30; done
echo "[$(date '+%F %T')] plain tabular finished" >> $LOG
$PY -W ignore cli.py train-tabular --hyperparams models/tabular/hyperparams_fb.json > data/models/tabular/train_tabular_v_4_0_fb.log 2>&1; echo "[$(date '+%F %T')] fb tabular exit $?" >> $LOG
$PY -W ignore cli.py family-holdout --hyperparams models/tabular/hyperparams.json --kind tabular > data/models/tabular/family_holdout_v_4_0.log 2>&1; echo "[$(date '+%F %T')] tabular holdout exit $?" >> $LOG
$PY -W ignore cli.py family-holdout --hyperparams models/tabular/hyperparams_fb.json --kind tabular > data/models/tabular/family_holdout_v_4_0_fb.log 2>&1; echo "[$(date '+%F %T')] fb tabular holdout exit $?" >> $LOG
echo "[$(date '+%F %T')] all done" >> $LOG
