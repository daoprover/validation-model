#!/usr/bin/bash
# 2026-12-12: clean harness + seed means (r2, fixed --artifacts), then refresh and verify the Hugging Face backup.
set -e
cd /home/sempai/Projects/validation-model
/home/sempai/miniconda3/envs/dao/bin/python -u scripts/cpu_batch.py runs/cpu_jobs/final_clean_r2_20261212.tsv
awk -F'\t' '$1 ~ /_r2_20261212$/ {s[$1]=$2} END {for (k in s) if (s[k] != "done") exit 1; if (length(s) != 2) exit 1}' runs/cpu_status.tsv
echo "$(date -Is) harness and seed means done; uploading to HF"
/home/sempai/.venvs/hf/upload_checkpoints.sh
mkdir -p runs/checks/hf_upload_20261212
/home/sempai/.venvs/hf/bin/python -I /home/sempai/.venvs/hf/hf_verify.py runs/checks/hf_upload_20261212/SHA256SUMS.txt
/home/sempai/.venvs/hf/bin/hf upload 7mpa1/validation-model-checkpoints runs/checks/hf_upload_20261212/SHA256SUMS.txt SHA256SUMS.txt --commit-message 'SHA256SUMS after the clean tip-seed retrains'
echo "$(date -Is) HF_VERIFIED"
