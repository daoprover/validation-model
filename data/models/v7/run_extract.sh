#!/usr/bin/bash
cd /home/sempai/Projects/validation-model
/home/sempai/miniconda3/envs/dao/bin/python -W ignore data/models/v7/extract_counterparties.py --workers 10 >> data/models/v7/extract_counterparties.log 2>&1
