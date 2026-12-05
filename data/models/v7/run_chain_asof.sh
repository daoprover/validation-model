#!/usr/bin/bash
# Wait for the span pass (unit v7-chain-span) to write "done:", then run the as-of ablation.
cd /home/sempai/Projects/validation-model
until grep -q "done:" data/models/v7/chain_span_*.log 2>/dev/null; do
  systemctl --user is-active -q v7-chain-span || { echo "span pass stopped without done" >&2; exit 1; }
  sleep 60
done
exec /home/sempai/miniconda3/envs/dao/bin/python -u -W ignore data/models/v7/ablation_chain_asof.py \
  >> data/models/v7/ablation_chain_asof_$(date +%Y%m%d_%H%M%S).log 2>&1
