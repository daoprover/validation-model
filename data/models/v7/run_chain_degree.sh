#!/usr/bin/bash
# Chain-wide counterparty degree pass (resumable); log to a new file per start.
cd /home/sempai/Projects/validation-model
exec /home/sempai/miniconda3/envs/dao/bin/python -u data/models/v7/chain_degree.py --workers 10 \
  >> data/models/v7/chain_degree_$(date +%Y%m%d_%H%M%S).log 2>&1
