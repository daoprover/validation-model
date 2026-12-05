#!/usr/bin/env bash
# Size- and family-balanced v3 split (dataset/split.py --strategy balanced), hard links of the split_v2 files.
set -u
cd /home/sempai/Projects/validation-model
/home/sempai/miniconda3/envs/dao/bin/python -W ignore dataset/split.py \
  data/assets/v2/split_v2/train data/assets/v2/split_v2/valid data/assets/v2/split_v2/test \
  data/assets/v2/split_v3 --seed 42 --link --workers 4 --strategy balanced --max-group 100 \
  --cache-index /media/sempai/data/validation-model/v2/cache/v1_fanout100_seed42/index.pkl
