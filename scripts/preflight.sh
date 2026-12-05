#!/usr/bin/env bash
# Preflight for the paper re-validation run (Run plan §2.1). Read-only: never mounts,
# edits fstab or starts services; it reports what is wrong and exits non-zero.
# Usage: bash scripts/preflight.sh [--lock runs/env.lock.txt]
set -u
REPO=/home/sempai/Projects/validation-model
PY=/home/sempai/miniconda3/envs/dao/bin/python
DRIVE=/mnt/mydrive
VM=$DRIVE/validation-model
SPLIT=$VM/v2/split_v4
CACHE=$VM/cache_v4/v1_fanout100_seed42
DATASET_END_BLOCK=975359
LOCK=${2:-$REPO/runs/env.lock.txt}
fail=0
ok()   { echo "OK    $*"; }
bad()  { echo "FAIL  $*"; fail=1; }
warn() { echo "WARN  $*"; }

# 1. drive mounted and in fstab
if findmnt -n "$DRIVE" >/dev/null; then ok "$DRIVE mounted ($(findmnt -n -o SOURCE "$DRIVE"))"; else bad "$DRIVE not mounted"; fi
if grep -qs "[[:space:]]$DRIVE[[:space:]]" /etc/fstab; then ok "$DRIVE in /etc/fstab"; else bad "$DRIVE missing from /etc/fstab"; fi

# 2. bitcoind reachable over REST and past the dataset end block
if info=$(curl -s --max-time 5 http://127.0.0.1:8332/rest/chaininfo.json); then
    blocks=$("$PY" -c 'import json,sys;d=json.loads(sys.argv[1]);print(d["blocks"],d["headers"])' "$info" 2>/dev/null)
    set -- $blocks
    if [ "${1:-0}" -ge "$DATASET_END_BLOCK" ]; then ok "bitcoind REST up, blocks ${1} / headers ${2} (dataset end $DATASET_END_BLOCK)"
    else bad "bitcoind at ${1:-?} < dataset end $DATASET_END_BLOCK"; fi
    [ "${1:-0}" -lt "${2:-0}" ] && warn "bitcoind still syncing (${1}/${2}): extra HDD load next to training"
else bad "bitcoind REST not reachable on 127.0.0.1:8332"; fi

# 3. paths readable
for p in "$SPLIT/train" "$SPLIT/valid" "$SPLIT/test" "$SPLIT/prune.pkl" "$SPLIT/split_report.json" \
         "$SPLIT/chain_features/node_chain_v1.npy" "$SPLIT/chain_features/node_chain_asof_v1.npy" \
         "$SPLIT/chain_features/node_chain_v1_index.npz" "$SPLIT/chain_features/node_chain_asof_v1_index.npz" \
         "$CACHE" "$VM/v8_node_chain"; do
    if [ -r "$p" ]; then ok "readable $p"; else bad "not readable $p"; fi
done
n_train=$(ls -f "$SPLIT/train" | grep -c '\.gexf$'); n_valid=$(ls -f "$SPLIT/valid" | grep -c '\.gexf$'); n_test=$(ls -f "$SPLIT/test" | grep -c '\.gexf$')
if [ "$n_train/$n_valid/$n_test" = "263219/44482/43800" ]; then ok "split_v4 sizes $n_train/$n_valid/$n_test"
else bad "split_v4 sizes $n_train/$n_valid/$n_test != 263219/44482/43800"; fi

# 4. free disk
root_free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); drive_free=$(df --output=avail -BG "$DRIVE" | tail -1 | tr -dc 0-9)
[ "$root_free" -ge 20 ] && ok "root free ${root_free}G" || warn "root free only ${root_free}G: write new run outputs to $DRIVE"
[ "$drive_free" -ge 100 ] && ok "$DRIVE free ${drive_free}G" || bad "$DRIVE free only ${drive_free}G"

# 5. GPU
if g=$(nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null); then ok "GPU $g"; else bad "no GPU"; fi
"$PY" -c 'import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)' && ok "torch sees CUDA" || bad "torch cannot see CUDA"

# 6. environment vs lock file
if [ -f "$LOCK" ]; then
    if diff -q <("$PY" -m pip freeze --all 2>/dev/null | sort) <(grep -v '^#' "$LOCK" | sort) >/dev/null; then ok "environment matches $LOCK"
    else bad "environment differs from $LOCK"; fi
else warn "no lock file $LOCK yet"; fi

# 7. linger for the queue runner
[ "$(loginctl show-user "$USER" -p Linger --value)" = yes ] && ok "linger enabled" || bad "linger disabled"

[ $fail -eq 0 ] && echo "PREFLIGHT PASSED" || echo "PREFLIGHT FAILED"
exit $fail
