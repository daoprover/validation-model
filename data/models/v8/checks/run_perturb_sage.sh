#!/usr/bin/bash
# Test-time perturbation of the node chain statistics for SAGE+AE v_12_0 (see perturb_node_chain.py).
# Inference only (about 20 minutes); safe next to one GNN training.
set -u
cd /home/sempai/Projects/validation-model
export OMP_NUM_THREADS=4
/home/sempai/miniconda3/envs/dao/bin/python -W ignore data/models/v8/perturb_node_chain.py \
    models/gnn/encoder/hyperparams_v8_nc.json >> data/models/v8/checks/perturb_sage.log 2>&1
echo "exit $?" >> data/models/v8/checks/perturb_sage.log
