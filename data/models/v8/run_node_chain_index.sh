#!/usr/bin/env bash
# v8: name the nodes of every cached split_v4 record (read-only pass over the GEXF files; resumable).
cd /home/sempai/Projects/validation-model
until mountpoint -q /mnt/mydrive; do sleep 30; done
exec /home/sempai/miniconda3/envs/dao/bin/python -u -W ignore data/models/v8/node_chain_index.py --workers 10 \
  >> data/models/v8/node_chain_index_$(date +%Y%m%d_%H%M%S).log 2>&1
