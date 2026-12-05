#!/usr/bin/bash
cd /home/sempai/Projects/validation-model
exec /home/sempai/miniconda3/envs/dao/bin/python -u -W ignore data/models/v7/time_control_chain_degree.py \
  >> data/models/v7/time_control_chain_degree_$(date +%Y%m%d_%H%M%S).log 2>&1
