#!/usr/bin/env bash
# Read-only recovery of the old NTFS volume on the USB SSD after an accidental mkfs.ext4 (2026-12-08).
# Run as:  sudo bash scripts/ssd_recover.sh
#
# Nothing is written to the SSD:
#   1. the disk and the partition are set read-only in the kernel (blockdev --setro; lasts until a replug);
#   2. NTFS keeps a copy of its boot sector in the last sector of the partition. That copy is read into a
#      file on the hard disk;
#   3. a read-only device-mapper device is built whose sector 0 is that saved boot sector and whose other
#      sectors are the SSD partition itself, so ntfs-3g sees the old NTFS volume;
#   4. it is mounted read-only (ntfs-3g) at /mnt/ssd_recover for user 1000. The files are then copied to the
#      hard disk with scripts/backup_ssd.py (as the normal user).
# Undo the view (still writes nothing):  sudo bash scripts/ssd_recover.sh cleanup
set -euo pipefail
DISK=/dev/sdc
DEV=/dev/sdc1
NAME=ssd_ntfs_ro
MNT=/mnt/ssd_recover
OUT=/mnt/mydrive/ssd_backup_20261208/recovery

[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }

if [ "${1:-}" = cleanup ]; then
    mountpoint -q "$MNT" && umount "$MNT"
    dmsetup info "$NAME" >/dev/null 2>&1 && dmsetup remove "$NAME"
    for loop in $(losetup -j "$OUT/backup_bootsector.bin" -O NAME -n); do losetup -d "$loop"; done
    echo "view removed; $DISK stays read-only until it is replugged (or: blockdev --setrw $DISK $DEV)"
    exit 0
fi

[ "$(cat /sys/class/block/sdc/device/model 2>/dev/null | xargs)" = "USB4 SSD DEVICE" ] || { echo "$DISK is not the USB SSD; stop"; exit 1; }
if findmnt -S "$DEV" >/dev/null; then echo "$DEV is mounted; stop"; exit 1; fi

blockdev --setro "$DISK"
blockdev --setro "$DEV"
echo "read-only: $DISK=$(blockdev --getro $DISK) $DEV=$(blockdev --getro $DEV)"

mkdir -p "$OUT"
SECTORS=$(blockdev --getsz "$DEV")
dd if="$DEV" of="$OUT/backup_bootsector.bin" bs=512 skip=$((SECTORS - 1)) count=1 status=none
dd if="$DEV" of="$OUT/partition_head_64k.bin" bs=512 count=128 status=none
chown 1000:1000 "$OUT" "$OUT"/*.bin

OEM=$(dd if="$OUT/backup_bootsector.bin" bs=1 skip=3 count=8 status=none)
if [ "$OEM" != "NTFS    " ]; then
    echo "the last sector of $DEV is not an NTFS boot sector (found '${OEM}'); stop. Next try: testdisk deeper search."
    exit 2
fi
NTFS_SECTORS=$(od -An -t u8 -j 40 -N 8 "$OUT/backup_bootsector.bin" | tr -d ' ')
MFT_LCN=$(od -An -t u8 -j 48 -N 8 "$OUT/backup_bootsector.bin" | tr -d ' ')
SPC=$(od -An -t u1 -j 13 -N 1 "$OUT/backup_bootsector.bin" | tr -d ' ')
echo "backup boot sector OK: NTFS sectors $NTFS_SECTORS (partition $SECTORS), sectors per cluster $SPC, MFT at cluster $MFT_LCN"

LOOP=$(losetup -r -f --show "$OUT/backup_bootsector.bin")
printf '0 1 linear %s 0\n1 %s linear %s 1\n' "$LOOP" $((SECTORS - 1)) "$DEV" | dmsetup create "$NAME" --readonly
mkdir -p "$MNT"
if mount -t ntfs-3g -o ro,uid=1000,gid=1000,umask=022 "/dev/mapper/$NAME" "$MNT"; then
    echo "mounted read-only at $MNT:"
    ls -la "$MNT" "$MNT/validation-model" 2>&1 | head -20
else
    echo "ntfs-3g could not mount the view (the MFT may be damaged). The read-only view /dev/mapper/$NAME stays for testdisk/photorec."
    exit 3
fi
