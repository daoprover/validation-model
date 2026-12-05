#!/usr/bin/env bash
# Run plan §1.1: checksums of the frozen inputs (split_v4, chain tables, labels, graph cache).
# Content hashes for files; for directories of many files (split folders, graph cache) the
# hash of the sorted "name size" manifest. Full content hash of the cache is a separate
# disk-heavy job (scripts/checksums_cache_content.sh).
set -u
VM=/mnt/mydrive/validation-model
S=$VM/v2/split_v4
REPO=/home/sempai/Projects/validation-model
OUT=${1:-$REPO/runs/CHECKSUMS.txt}
{
echo "# CHECKSUMS for the paper re-validation run, $(date -Is), host $(hostname)"
echo "# kind  sha256  path  (manifest = sha256 of sorted 'name size' lines of the directory)"
for d in train valid test excluded; do
  n=$(find "$S/$d" -maxdepth 1 -type f | wc -l)
  h=$(find "$S/$d" -maxdepth 1 -type f -printf '%f %s\n' | LC_ALL=C sort | sha256sum | cut -d' ' -f1)
  echo "manifest $h $S/$d files=$n"
done
for f in "$S/prune.pkl" "$S/split_report.json" "$S"/chain_features/* "$VM"/v8_node_chain/*.npz; do
  echo "file $(sha256sum "$f" | cut -d' ' -f1) $f size=$(stat -c %s "$f")"
done
for c in "$VM"/cache_v4/*/; do
  n=$(find "$c" -maxdepth 1 -type f | wc -l)
  h=$(find "$c" -maxdepth 1 -type f -printf '%f %s\n' | LC_ALL=C sort | sha256sum | cut -d' ' -f1)
  echo "manifest $h $c files=$n"
done
cd "$REPO/data/external" && find . -type f ! -name '*.log' -printf '%P\n' | LC_ALL=C sort | while read -r f; do
  echo "file $(sha256sum "$f" | cut -d' ' -f1) data/external/$f"
done
} > "$OUT.tmp" && mv "$OUT.tmp" "$OUT"
echo "wrote $OUT ($(wc -l < "$OUT") lines)"
