#!/usr/bin/env bash
# GPU queue job (paper run W2): score one GNN config on validation and test WITHOUT touching any stored
# scores of a published run (C5, C20).
#   score_gnn.sh <config relative to this dev tree> <source weights best.pt> <tag>
# 1. The config's run dir (= parent of testing.model_path) gets a read-only copy of the source weights,
#    unless the run dir is the source's own (a run trained by the paper run itself, e.g. v_12_2).
#    The source run must be finished (final.pt next to it), so a training's moving best.pt is never scored.
# 2. evaluation/rescore_identity.py produce writes /mnt/.../paper_run/rescore/<tag>_<split>.npz (never overwritten).
# 3. Those files are installed read-only as <run dir>/scores_<split>.npz, which the W5 harness reads.
# Every step is skipped when its output exists (the job can be re-run after a reboot). Working directory:
# the main repository (relative ./data paths of the configs); code from this dev tree.
set -euo pipefail
DEV="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
PY=/home/sempai/miniconda3/envs/dao/bin/python
RESCORE=/mnt/mydrive/validation-model/paper_run/rescore
CONFIG="$DEV/$1"; SRC="$2"; TAG="$3"
[ -f "$CONFIG" ] || { echo "missing config $CONFIG"; exit 2; }
[ -f "$(dirname "$SRC")/final.pt" ] || { echo "$(dirname "$SRC") has no final.pt: training not finished"; exit 3; }
RUN_DIR="$($PY -c 'import json,os,sys; print(os.path.dirname(json.load(open(sys.argv[1]))["testing"]["model_path"]))' "$CONFIG")"
if [ "$(realpath -m "$RUN_DIR/best.pt")" != "$(realpath -m "$SRC")" ]; then
    mkdir -p "$RUN_DIR"
    [ -e "$RUN_DIR/best.pt" ] || install -m 444 "$SRC" "$RUN_DIR/best.pt"
    cmp -s "$SRC" "$RUN_DIR/best.pt" || { echo "$RUN_DIR/best.pt differs from $SRC"; exit 4; }
    sha256sum "$SRC" > "$RUN_DIR/best.pt.source.sha256"
    echo "$SRC" >> "$RUN_DIR/best.pt.source.sha256"
fi
mkdir -p "$RESCORE"
for SPLIT in valid test; do
    OUT="$RESCORE/${TAG}_${SPLIT}.npz"
    [ -e "$OUT" ] || $PY -W ignore "$DEV/evaluation/rescore_identity.py" produce --queue-job \
        --hyperparams "$CONFIG" --kind gnn --split "$SPLIT" --out "$OUT"
    [ -e "$RUN_DIR/scores_$SPLIT.npz" ] || install -m 444 "$OUT" "$RUN_DIR/scores_$SPLIT.npz"
    cmp -s "$OUT" "$RUN_DIR/scores_$SPLIT.npz" || { echo "$RUN_DIR/scores_$SPLIT.npz differs from $OUT"; exit 5; }
done
echo "scored $TAG -> $RUN_DIR (git $(git -C "$DEV" rev-parse --short=12 HEAD))"
