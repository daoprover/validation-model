#!/usr/bin/env bash
# Steps 3-6 of scripts/ssd_overnight.sh, after the author accepted the v2 loss (2026-12-09 morning, "Yes, use the
# SSD"; check 2 of the chain had a wrong premise, see runs/STATE.md). Waits for the running HDD job's next epoch
# checkpoint, stops lane A there (the job resumes from last.pt as its _ssd2 twin), renames the recovered folders,
# mounts the SSD, copies the cache with read-back hashes, re-queues and starts both lanes. Any failure: training
# resumes on the HDD. Log runs/logs/ssd_resume.log.
set -uo pipefail
cd /home/sempai/Projects/validation-model
P=/home/sempai/miniconda3/envs/dao/bin/python
B=/mnt/mydrive/ssd_backup_20261208
C=/mnt/mydrive/validation-model/paper_run/cache_ssd
SRC=/mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42
DST=/media/sempai/data/validation-model/cache_v4/v1_fanout100_seed42
LAST=data/models/w4/gine_2024/v_13_0/last.pt
log() { echo "[$(date '+%F %T')] $*"; }
resume_hdd() {
    log "STOP: $1. Training resumes on the HDD."
    rm -f runs/queue.pause
    systemctl --user start paper-queue
    exit 1
}

# 0. Stop lane A right after the next epoch checkpoint of the running HDD job.
touch runs/queue.pause runs/queue.pause.B
m0=$(stat -c %Y "$LAST")
log "waiting for the next epoch checkpoint ($LAST, now $(date -d @$m0 +%T))"
until [ "$(stat -c %Y "$LAST")" != "$m0" ] || ! systemctl --user is-active -q paper-queue; do sleep 5; done
sleep 20
systemctl --user stop paper-queue
log "paper-queue stopped after the checkpoint of $(date -r "$LAST" +%T); status: $(tail -1 runs/queue_runner.log)"

# 3. Folder names.
mkdir -p "$B/recovered/validation-model/v2/cache"
if [ -d "$B/recovered/_orphans/30" ] && [ ! -e "$B/recovered/validation-model/v2/cache/v1_fanout100_seed42" ]; then
    mv "$B/recovered/_orphans/30" "$B/recovered/validation-model/v2/cache/v1_fanout100_seed42"
fi
if [ -d "$B/recovered/_orphans/27/pilot" ] && [ ! -e "$B/recovered/validation-model/pilot" ]; then
    mv "$B/recovered/_orphans/27/pilot" "$B/recovered/validation-model/pilot"
fi
log "folders renamed: $(ls $B/recovered/validation-model | tr '\n' ' '); left in _orphans: $(ls $B/recovered/_orphans 2>/dev/null | tr '\n' ' ')"

# 4. Mount.
[ "$(cat /sys/class/block/sdb/ro)" = 0 ] && [ "$(cat /sys/class/block/sdb1/ro)" = 0 ] || resume_hdd "the SSD is read-only"
[ "$(cat /sys/class/block/sdb/device/model | xargs)" = "USB4 SSD DEVICE" ] || resume_hdd "/dev/sdb is not the USB SSD"
findmnt -S /dev/sdb1 >/dev/null || udisksctl mount --no-user-interaction -b /dev/sdb1 || resume_hdd "mount failed"
[ "$(findmnt -no TARGET /dev/sdb1)" = /media/sempai/data ] || resume_hdd "the SSD mounted at $(findmnt -no TARGET /dev/sdb1)"
[ "$(findmnt -no FSTYPE /dev/sdb1)" = ext4 ] || resume_hdd "the SSD is not ext4"
mkdir -p "$DST"
log "SSD mounted: $(df -h /media/sempai/data | tail -1)"

# 5. Copy with read-back hashes.
$P -I -c "
import os, pickle
rows = []
with os.scandir('$SRC') as it:
    for e in it:
        rows.append((e.name, e.inode(), e.stat(follow_symlinks=False).st_size))
pickle.dump(rows, open('$C/listing_20261209.pkl', 'wb'))
print(len(rows), 'files', sum(r[2] for r in rows) / 1e9, 'GB')
" || resume_hdd "listing the HDD cache failed"
$P -I -u scripts/copy_cache_ssd.py --listing $C/listing_20261209.pkl --src "$SRC" --dst "$DST" \
    --manifest $C/manifest_ext4.tsv --report runs/checks/cache_ssd_copy.json || resume_hdd "the cache copy did not pass"
log "cache copy passed: $($P -c "import json; r=json.load(open('runs/checks/cache_ssd_copy.json')); print(r['files_in_manifest'], 'files', r['seconds'], 's')")"

# 6. Queue and lanes.
$P scripts/queue_ssd2.py --apply || resume_hdd "re-queue failed"
rm -f runs/queue.pause runs/queue.pause.B
systemctl --user start paper-queue
systemctl --user enable paper-queue-b
systemctl --user start --no-block paper-queue-b
log "queue started: lane A runs the identity check first; lane B waits for runs/checks/cache_ssd.ok"
