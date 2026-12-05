#!/usr/bin/env bash
# Copy the v4 graph cache off the NTFS disk (its folder index is damaged: ntfs3 broke it
# at 2026-11-16 00:09 and still warns when listing it) to ext4. Reads only from NTFS;
# the source stays as it is. Skips the one leftover *.pt.tmp of the failed write.
set -u
cd /home/sempai/Projects/validation-model
LOG=data/models/v4/pipeline_v4.log
SRC=/media/sempai/data/validation-model/v2/cache/v1_fanout100_seed42/
DST=/mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42/
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
if [ -e "$DST" ]; then log "cache copy v4: $DST already exists; not copying"; exit 1; fi
mkdir -p "$DST"
log "cache copy v4: start $SRC -> $DST (log: data/models/v4/cache_copy_v4.log)"
rsync -a --exclude '*.tmp' --info=progress2,stats2 "$SRC" "$DST" > data/models/v4/cache_copy_v4.log 2>&1
code=$?
src_count=$(find "$SRC" -maxdepth 1 -type f ! -name '*.tmp' | wc -l)
dst_count=$(find "$DST" -maxdepth 1 -type f | wc -l)
log "cache copy v4: rsync exit $code, files source $src_count, copy $dst_count"
if [ "$code" = 0 ] && [ "$src_count" = "$dst_count" ]; then
  log "cache copy v4: done, exit code 0"
else
  log "cache copy v4: done, exit code 1"
fi
