#!/usr/bin/env bash
# Waits for /mnt/mydrive (data/assets/v2) to be mounted, then resumes GraphSAGE+autoencoder.
cd /home/sempai/Projects/validation-model
until [ -d /mnt/mydrive/validation-model/v2/cache ]; do sleep 30; done
echo "[$(date '+%F %T')] /mnt/mydrive mounted; resuming sage_autoencoder" >> data/models/baselines_v_4_0.log
exec bash data/models/resume_sage_autoencoder_v_4_0.sh
