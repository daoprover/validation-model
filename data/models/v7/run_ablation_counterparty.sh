#!/usr/bin/bash
# Waits for dao-v7-extract to finish, then runs the counterparty ablation.
cd /home/sempai/Projects/validation-model
LOG=data/models/v7/extract_counterparties.log
until grep -q "all done" "$LOG"; do
  if ! systemctl --user is-active --quiet dao-v7-extract && ! grep -q "all done" "$LOG"; then
    echo "$(date '+%F %T') extraction stopped without 'all done'; not running the ablation" >> data/models/v7/ablation_counterparty.log
    exit 1
  fi
  sleep 60
done
echo "$(date '+%F %T') extraction done; ablation starts" >> data/models/v7/ablation_counterparty.log
/home/sempai/miniconda3/envs/dao/bin/python -W ignore data/models/v7/ablation_counterparty.py >> data/models/v7/ablation_counterparty.log 2>&1
echo "$(date '+%F %T') ablation exit $?" >> data/models/v7/ablation_counterparty.log
