#!/usr/bin/bash
# Usage: run_validate_degree_model.sh [full|asof]
cd /home/sempai/Projects/validation-model
export DEGREE_KIND=${1:-full}
exec /home/sempai/miniconda3/envs/dao/bin/python -u -W ignore data/models/v7/validate_degree_model.py \
  >> data/models/v7/validate_degree_model_${DEGREE_KIND}_$(date +%Y%m%d_%H%M%S).log 2>&1
