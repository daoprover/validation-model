#!/usr/bin/bash
# 2026-12-11: wait until the three clean tip-seed retrains are done, then run the clean seedmean, harness and seed means.
# Stops (exit 1) without running anything if any retrain ends in a state other than done.
cd /home/sempai/Projects/validation-model || exit 1
IDS="gine_v_12_0_s43c_20261211 gine_v_12_0_s44c_20261211 sage_ae_v_12_0_s44c_20261211"
while true; do
  n=0
  for id in $IDS; do
    st=$(awk -F'\t' -v id="$id" '$1==id {s=$2} END {print s}' runs/queue_status.tsv | tr -d '\0')
    case "$st" in
      done) n=$((n+1));;
      failed*|skipped*|interrupted*) echo "$(date -Is) $id ended as $st; not running the CPU jobs"; exit 1;;
    esac
  done
  [ "$n" -eq 3 ] && break
  sleep 120
done
echo "$(date -Is) all three retrains done"
exec /home/sempai/miniconda3/envs/dao/bin/python -u scripts/cpu_batch.py runs/cpu_jobs/final_clean_20261211.tsv
