#!/usr/bin/bash
cd /home/sempai/Projects/validation-model
exec /home/sempai/miniconda3/envs/dao/bin/python -u data/models/v7/chain_span.py --workers 10 \
  >> data/models/v7/chain_span_$(date +%Y%m%d_%H%M%S).log 2>&1
