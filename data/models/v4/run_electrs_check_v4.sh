#!/usr/bin/env bash
# Layer 3 of the top-up v4 validation: start electrs as this user (the system
# electrs.service runs as "bitcoin" and cannot open the index owned by sempai),
# wait until it has caught up with bitcoind, check a sample against it, stop it.
# Runs after dao-validate-v4 so electrs does not compete with graph writing for the disk.
set -u
cd /home/sempai/Projects/validation-model
LOG=data/models/v4/pipeline_v4.log
PY=/home/sempai/miniconda3/envs/dao/bin/python
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "electrs check v4: waiting for dao-topup-v4 and dao-validate-v4 to finish"
while systemctl --user is-active --quiet dao-topup-v4 || systemctl --user is-active --quiet dao-validate-v4; do sleep 60; done
if [ ! -f data/assets/v2/scan_topup3/manifest.json ]; then
  log "electrs check v4: no manifest.json, the top-up did not finish; not starting electrs"
  exit 1
fi

log "electrs check v4: starting electrs as unit dao-electrs (log: journalctl --user -u dao-electrs)"
systemd-run --user --unit=dao-electrs --collect -p Restart=on-failure -p RestartSec=20 \
  /usr/local/bin/electrs --conf /etc/electrs/config.toml >> "$LOG" 2>&1

# Wait (up to 6 h) until electrs answers and has indexed bitcoind's tip.
synced=0
for _ in $(seq 1 360); do
  if "$PY" - <<'EOF' 2>/dev/null
import sys
from utils.node_client import BitcoindRPC, ElectrsClient, load_rpc_auth
tip = ElectrsClient("127.0.0.1", 50001, 30).call("blockchain.headers.subscribe")["height"]
blocks = BitcoindRPC("http://127.0.0.1:8332", load_rpc_auth("/mnt/mydrive/bitcoin/bitcoin.conf", None), 30).call("getblockcount")
print(f"electrs {tip}, bitcoind {blocks}")
sys.exit(0 if tip >= blocks - 1 else 1)
EOF
  then synced=1; break; fi
  sleep 60
done

if [ "$synced" = 1 ]; then
  log "electrs check v4: electrs is synced; start (log: data/models/v4/validate_electrs_v4.log)"
  "$PY" -m index.validate_topup --hyperparams models/gnn/sage/hyperparams_topup_v4.json --skip-graphs \
    >> data/models/v4/validate_electrs_v4.log 2>&1
  log "electrs check v4: done, exit code $?"
else
  log "electrs check v4: electrs did not sync within 6 h; check skipped"
fi
systemctl --user stop dao-electrs
log "electrs check v4: electrs stopped"
