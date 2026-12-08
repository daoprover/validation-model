#!/usr/bin/env bash
# Overnight chain (2026-12-08/09, the author's go-ahead): finish the SSD recovery, check it, then put the graph
# cache on the ext4 SSD and restart training from it. Any failed check: training resumes on the HDD and the
# SSD is left as it is. Run as a user unit; log runs/logs/ssd_overnight.log.
set -uo pipefail
cd /home/sempai/Projects/validation-model
P=/home/sempai/miniconda3/envs/dao/bin/python
B=/mnt/mydrive/ssd_backup_20261208
R=$B/recovery
C=/mnt/mydrive/validation-model/paper_run/cache_ssd
SRC=/mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42
DST=/media/sempai/data/validation-model/cache_v4/v1_fanout100_seed42
log() { echo "[$(date '+%F %T')] $*"; }
resume_hdd() {
    log "STOP: $1. Training resumes on the HDD; the SSD is left as it is."
    rm -f runs/queue.pause
    systemctl --user start paper-queue
    exit 1
}

log "waiting for the recovery copy (ntfs-extract)"
until ! systemctl --user is-active -q ntfs-extract; do sleep 60; done
log "recovery copy ended: $(tail -1 $R/extract.log)"

# 1. The recovery report: no copy errors, no read-back mismatches.
$P - <<'EOF' || resume_hdd "the recovery report is not clean"
import json, sys
s = json.load(open("/mnt/mydrive/ssd_backup_20261208/recovery/recovered_report.json"))["summary"]
print(s)
sys.exit(0 if s["files"] > 0 and s["errors"] == 0 and s["readback_mismatch"] == 0 else 1)
EOF

# 2. The recovered v2 cache files equal the 2,999 copied before the format (damaged-flagged files excepted).
$P - <<'EOF' || resume_hdd "recovered v2 files differ from the pre-format backup"
import json, sys
pre = "validation-model/v2/cache/v1_fanout100_seed42/"
backup = {}
for line in open("/mnt/mydrive/ssd_backup_20261208/manifest.tsv"):
    rel, size, digest = line.rstrip("\n").split("\t")
    if rel.startswith(pre):
        backup[rel[len(pre):]] = (int(size), digest)
rec, status = {}, {}
for line in open("/mnt/mydrive/ssd_backup_20261208/recovery/recovered_manifest.tsv"):
    rel, size, digest, flag = line.rstrip("\n").split("\t")
    if rel.startswith("_orphans/30/"):
        rec[rel[12:]] = (int(size), digest)
        status[rel[12:]] = flag
same = [k for k in backup if rec.get(k) == backup[k]]
missing = [k for k in backup if k not in rec]
differ = [k for k in backup if k in rec and rec[k] != backup[k]]
differ_ok = [k for k in differ if status[k] != "damaged"]
out = {"backup_files": len(backup), "identical": len(same), "missing": missing, "differ": differ,
       "differ_not_flagged": differ_ok}
json.dump(out, open("runs/checks/ssd_recovery_v2_check.json", "w"), indent=1)
print({k: (len(v) if isinstance(v, list) else v) for k, v in out.items()})
sys.exit(0 if not missing and not differ_ok and len(backup) == 2999 else 1)
EOF

# 3. Restore the folder names of the two lost directories.
mkdir -p "$B/recovered/validation-model/v2/cache"
if [ -d "$B/recovered/_orphans/30" ] && [ ! -e "$B/recovered/validation-model/v2/cache/v1_fanout100_seed42" ]; then
    mv "$B/recovered/_orphans/30" "$B/recovered/validation-model/v2/cache/v1_fanout100_seed42"
fi
if [ -d "$B/recovered/_orphans/27/pilot" ] && [ ! -e "$B/recovered/validation-model/pilot" ]; then
    mv "$B/recovered/_orphans/27/pilot" "$B/recovered/validation-model/pilot"
fi
log "folders renamed: $(ls $B/recovered/validation-model | tr '\n' ' '); left in _orphans: $(ls $B/recovered/_orphans 2>/dev/null | tr '\n' ' ')"

# 4. The SSD must be writable (the author's blockdev --setrw) and mount at /media/sempai/data.
[ "$(cat /sys/class/block/sdb/ro 2>/dev/null)" = 0 ] && [ "$(cat /sys/class/block/sdb1/ro 2>/dev/null)" = 0 ] \
    || resume_hdd "the SSD is still read-only (sudo blockdev --setrw /dev/sdb /dev/sdb1)"
[ "$(cat /sys/class/block/sdb/device/model | xargs)" = "USB4 SSD DEVICE" ] || resume_hdd "/dev/sdb is not the USB SSD"
udisksctl mount --no-user-interaction -b /dev/sdb1 || resume_hdd "mount failed"
[ "$(findmnt -no TARGET /dev/sdb1)" = /media/sempai/data ] || { udisksctl unmount -b /dev/sdb1; resume_hdd "the SSD mounted at $(findmnt -no TARGET /dev/sdb1), not /media/sempai/data"; }
[ "$(findmnt -no FSTYPE /dev/sdb1)" = ext4 ] || resume_hdd "the SSD is not ext4"
mkdir -p "$DST"
log "SSD mounted: $(df -h /media/sempai/data | tail -1)"

# 5. Copy the cache with a per-file read-back hash check (fresh listing and manifest).
$P -I -c "
import os, pickle
d = '$SRC'
rows = []
with os.scandir(d) as it:
    for e in it:
        rows.append((e.name, e.inode(), e.stat(follow_symlinks=False).st_size))
pickle.dump(rows, open('$C/listing_20261209.pkl', 'wb'))
print(len(rows), 'files', sum(r[2] for r in rows) / 1e9, 'GB')
" || resume_hdd "listing the HDD cache failed"
$P -I -u scripts/copy_cache_ssd.py --listing $C/listing_20261209.pkl --src "$SRC" --dst "$DST" \
    --manifest $C/manifest_ext4.tsv --report runs/checks/cache_ssd_copy.json || resume_hdd "the cache copy did not pass"
log "cache copy passed: $($P -c "import json; r=json.load(open('runs/checks/cache_ssd_copy.json')); print(r['files_in_manifest'], 'files', r['seconds'], 's')")"

# 6. Queue: _ssd2 jobs (identity check first), pending _hdd twins skipped, lane B for as-of seeds and placement.
$P scripts/queue_ssd2.py --apply || resume_hdd "re-queue failed"
rm -f runs/queue.pause runs/queue.pause.B
systemctl --user start paper-queue
systemctl --user enable paper-queue-b
systemctl --user start --no-block paper-queue-b
log "queue started: lane A runs the identity check first; lane B waits for runs/checks/cache_ssd.ok"
