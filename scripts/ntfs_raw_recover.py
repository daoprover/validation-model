"""Read-only recovery of files from an NTFS volume whose MFT start was overwritten (SSD, 2026-12-08).

The volume can no longer be mounted: mkfs.ext4 overwrote the first MFT records ($MFT, the root directory, ...).
The other MFT records are still on the device. This tool never writes to the device:

  scan     read the whole device, find every 1 KiB-aligned "FILE" record whose fixups check out and that is in
           use, parse $STANDARD_INFORMATION, $FILE_NAME and the unnamed $DATA attribute (resident data or the
           run list; extension records are merged by base record), and save the table (pickle) on the hard disk.
  extract  rebuild paths from the parent references (a missing parent becomes ``_orphans/<record>``), mark every
           file whose clusters overlap a list of overwritten ranges (--damaged, inclusive cluster ranges, from the
           ext4 metadata of the new file system), and copy each file to --out with its mtime. Files are hashed
           while read and re-read from the hard disk after a batched sync. A manifest and a JSON report are written;
           re-running skips files already in the manifest.

    ntfs_raw_recover.py scan    --device /dev/sdc1 --table records.pkl
    ntfs_raw_recover.py extract --device /dev/sdc1 --table records.pkl --out DIR --manifest m.tsv --report r.json
                                [--damaged ranges.txt] [--skip-created-after 2026-12-08T19:00:00+02:00]
                                [--only-prefix validation-model/pilot]
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import pickle
import struct
import sys
import time

RECORD = 1024
CHUNK = 64 << 20
ROOT = 5
FILETIME_EPOCH = 116444736000000000  # 100 ns ticks from 1601 to 1970


def filetime_ns(value):
    return (value - FILETIME_EPOCH) * 100


def fixup(buf, sector=512):
    """Apply the update sequence array in place; False if a sector's check value does not match."""
    usa_offset, usa_count = struct.unpack_from("<HH", buf, 4)
    if usa_count < 2 or usa_offset + 2 * usa_count > len(buf) or (usa_count - 1) * sector > len(buf):
        return False
    usn = buf[usa_offset:usa_offset + 2]
    for i in range(1, usa_count):
        end = i * sector - 2
        if buf[end:end + 2] != usn:
            return False
        buf[end:end + 2] = buf[usa_offset + 2 * i:usa_offset + 2 * i + 2]
    return True


def runlist(data, offset):
    """[(start vcn, length in clusters, lcn or None for sparse)] of an NTFS mapping pairs array."""
    runs, vcn, lcn = [], 0, 0
    while offset < len(data):
        header = data[offset]
        if header == 0:
            break
        len_size, off_size = header & 0x0F, header >> 4
        offset += 1
        if len_size == 0 or offset + len_size + off_size > len(data):
            raise ValueError("bad run header")
        length = int.from_bytes(data[offset:offset + len_size], "little")
        offset += len_size
        if off_size:
            delta = int.from_bytes(data[offset:offset + off_size], "little", signed=True)
            offset += off_size
            lcn += delta
            runs.append((vcn, length, lcn))
        else:
            runs.append((vcn, length, None))
        vcn += length
    return runs


def parse_record(buf):
    """dict for an in-use record with fixups applied, else None."""
    if buf[:4] != b"FILE":
        return None
    buf = bytearray(buf)
    if not fixup(buf):
        return None
    seq, _, attr_offset, flags, used = struct.unpack_from("<HHHHI", buf, 16)
    if not flags & 1 or attr_offset >= RECORD or used > RECORD:
        return None
    base_ref = struct.unpack_from("<Q", buf, 32)[0]
    usa_offset = struct.unpack_from("<H", buf, 4)[0]
    # NTFS 3.1 headers (update sequence array at 0x30) store the record number at 0x2C; older ones (0x2A) do not.
    number = struct.unpack_from("<I", buf, 44)[0] if usa_offset >= 0x30 else None
    rec = {"number": number, "usa": usa_offset, "seq": seq, "dir": bool(flags & 2), "base": base_ref & 0xFFFFFFFFFFFF,
           "names": [], "data": None, "ext_runs": [], "ctime": None, "mtime": None, "attr_list": False}
    pos = attr_offset
    while pos + 16 <= used:
        kind, length = struct.unpack_from("<II", buf, pos)
        if kind == 0xFFFFFFFF or length < 16 or pos + length > RECORD:
            break
        nonresident, name_len = buf[pos + 8], buf[pos + 9]
        if kind == 0x10 and not nonresident:
            content = pos + struct.unpack_from("<H", buf, pos + 20)[0]
            ctime, _, mtime = struct.unpack_from("<QQQ", buf, content)
            rec["ctime"], rec["mtime"] = filetime_ns(ctime), filetime_ns(mtime)
        elif kind == 0x20:
            rec["attr_list"] = True
        elif kind == 0x30 and not nonresident:
            content = pos + struct.unpack_from("<H", buf, pos + 20)[0]
            parent = struct.unpack_from("<Q", buf, content)[0]
            fn_len, namespace = buf[content + 64], buf[content + 65]
            name = bytes(buf[content + 66:content + 66 + 2 * fn_len]).decode("utf-16-le", "replace")
            rec["names"].append((namespace, parent & 0xFFFFFFFFFFFF, parent >> 48, name))
        elif kind == 0x80 and name_len == 0:
            if nonresident:
                start_vcn, last_vcn = struct.unpack_from("<QQ", buf, pos + 16)
                run_offset = struct.unpack_from("<H", buf, pos + 32)[0]
                alloc, real, init = struct.unpack_from("<QQQ", buf, pos + 40)
                compressed = struct.unpack_from("<H", buf, pos + 12)[0] & 0x00FF
                try:
                    runs = runlist(bytes(buf[pos:pos + length]), run_offset)
                except ValueError:
                    runs = None
                piece = {"start_vcn": start_vcn, "runs": runs}
                if start_vcn == 0:
                    rec["data"] = {"resident": False, "real": real, "init": init, "compressed": bool(compressed)}
                rec["ext_runs"].append(piece)
            else:
                content_len = struct.unpack_from("<I", buf, pos + 16)[0]
                content = pos + struct.unpack_from("<H", buf, pos + 20)[0]
                rec["data"] = {"resident": True, "bytes": bytes(buf[content:content + content_len])}
        pos += length
    return rec


def scan(args):
    size = os.path.getsize(args.device) if os.path.isfile(args.device) else None
    with open(args.device, "rb", buffering=0) as dev:
        if size is None:
            size = dev.seek(0, os.SEEK_END)
            dev.seek(0)
        found, extensions, bad, offset, started = [], [], 0, 0, time.time()
        while offset < size:
            dev.seek(offset)
            chunk = dev.read(min(CHUNK, size - offset))
            if not chunk:
                break
            at = chunk.find(b"FILE")
            while at != -1:
                if (offset + at) % RECORD == 0 and at + RECORD <= len(chunk):
                    rec = parse_record(chunk[at:at + RECORD])
                    if rec is None:
                        bad += 1
                    else:
                        rec["where"] = offset + at
                        (extensions if rec["base"] else found).append(rec)
                at = chunk.find(b"FILE", at + 1)
            offset += len(chunk)
            if (offset // CHUNK) % 64 == 0:
                elapsed = time.time() - started
                print(f"{offset / 2**30:.0f}/{size / 2**30:.0f} GiB, {len(found)} records, {len(extensions)} extension "
                      f"records, {bad} rejected, {offset / 1e6 / max(elapsed, 1):.0f} MB/s", flush=True)
    # Record numbers: the stored one (NTFS 3.1 headers), else the position in the MFT counted from its start
    # (--mft-offset, bytes; right for the contiguous part of the MFT). Checked below through parent references.
    records, positional = {}, 0
    for rec in found:
        if rec["number"] is None:
            if args.mft_offset is None or rec["where"] < args.mft_offset:
                continue
            rec["number"] = (rec["where"] - args.mft_offset) // RECORD
            positional += 1
        old = records.get(rec["number"])
        if old is None or old["seq"] <= rec["seq"]:
            records[rec["number"]] = rec
    for ext in extensions:
        base = records.get(ext["base"])
        if base is not None:
            base["ext_runs"].extend(ext["ext_runs"])
            if base["data"] is None and ext["data"] is not None:
                base["data"] = ext["data"]
    with open(args.table, "wb") as handle:
        pickle.dump({"records": records, "n_extensions": len(extensions), "rejected": bad, "size": size}, handle)
    # Consistency: a parent reference should name an existing directory record with the same sequence number.
    parents = [name[1:3] for rec in records.values() for name in rec["names"][:1]]
    good = sum(1 for number, seq in parents if number in records and records[number]["dir"] and records[number]["seq"] == seq)
    missing = sum(1 for number, _ in parents if number not in records)
    print(json.dumps({"records": len(records), "positional_numbers": positional, "extensions": len(extensions),
                      "rejected": bad, "parent_refs": len(parents), "parent_refs_matching_dir_and_seq": good,
                      "parent_refs_to_missing_records": missing, "seconds": round(time.time() - started)}), flush=True)


def best_name(rec):
    names = [n for n in rec["names"] if n[0] != 2]  # namespace 2 = DOS 8.3 short name
    names = names or rec["names"]
    return min(names, key=lambda n: {1: 0, 3: 1, 0: 2}.get(n[0], 3)) if names else None


def paths(records):
    cache = {ROOT: ""}

    def resolve(number, depth=0):
        if number in cache:
            return cache[number]
        rec = records.get(number)
        name = best_name(rec) if rec else None
        if name is None or depth > 64:
            cache[number] = f"_orphans/{number}"
            return cache[number]
        parent = name[1]
        prefix = resolve(parent, depth + 1) if parent != number else f"_orphans/{number}"
        cache[number] = f"{prefix}/{name[3]}" if prefix else name[3]
        return cache[number]

    return {n: resolve(n) for n in records}


def load_ranges(path):
    ranges = []
    if path:
        for line in open(path):
            if line.strip() and not line.startswith("#"):
                a, b = line.split()[:2]
                ranges.append((int(a), int(b)))
    ranges.sort()
    return ranges


def overlaps(runs, ranges):
    import bisect
    starts = [a for a, _ in ranges]
    for _, length, lcn in runs:
        if lcn is None:
            continue
        lo, hi = lcn, lcn + length - 1
        i = bisect.bisect_right(starts, hi)
        if i and ranges[i - 1][1] >= lo:
            return True
    return False


def file_runs(rec):
    runs = []
    for piece in sorted(rec["ext_runs"], key=lambda p: p["start_vcn"]):
        if piece["runs"] is None:
            return None
        runs.extend(piece["runs"])
    return runs


def read_file(dev, rec, cluster, handle):
    """Write the file's bytes to handle; return (size, hash)."""
    data = rec["data"]
    digest = hashlib.blake2b(digest_size=16)
    if data["resident"]:
        handle.write(data["bytes"])
        digest.update(data["bytes"])
        return len(data["bytes"]), digest.hexdigest()
    remaining, init_left = data["real"], data["init"]
    for _, length, lcn in file_runs(rec):
        if remaining <= 0:
            break
        nbytes = min(length * cluster, remaining)
        if lcn is None:
            block = bytes(nbytes)
        else:
            dev.seek(lcn * cluster)
            block = dev.read(nbytes)
            if len(block) != nbytes:
                raise OSError(5, "short read")
        if init_left < nbytes:
            block = block[:max(init_left, 0)] + bytes(nbytes - max(init_left, 0))
        init_left -= nbytes
        handle.write(block)
        digest.update(block)
        remaining -= nbytes
    if remaining > 0:
        raise ValueError("run list shorter than the file")
    return data["real"], digest.hexdigest()


def hash_file(path):
    digest = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as handle:
        os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extract(args):
    table = pickle.load(open(args.table, "rb"))
    records = table["records"]
    cluster = args.cluster
    skip_after = (int(dt.datetime.fromisoformat(args.skip_created_after).timestamp() * 1e9)
                  if args.skip_created_after else None)
    ranges = load_ranges(args.damaged)
    where = paths(records)
    done = {}
    if os.path.exists(args.manifest):
        for line in open(args.manifest):
            parts = line.rstrip("\n").split("\t")
            done[parts[0]] = parts
    report = {"files": 0, "bytes": 0, "skipped_new": 0, "skipped_prefix": 0, "orphans": 0, "damaged": [],
              "no_data": [], "bad_runs": [], "compressed": [], "errors": [], "readback_mismatch": []}
    pending, started = [], time.time()
    manifest = open(args.manifest, "a")

    def settle():
        os.sync()
        for rel, dst, size, digest, status in pending:
            if hash_file(dst) != digest:
                report["readback_mismatch"].append(rel)
                os.replace(dst, dst + ".bad")
                continue
            manifest.write(f"{rel}\t{size}\t{digest}\t{status}\n")
        manifest.flush()
        pending.clear()

    with open(args.device, "rb", buffering=0) as dev:
        files = sorted((n for n, r in records.items() if not r["dir"] and n >= 16), key=lambda n: where[n])
        for count, number in enumerate(files, 1):
            rec, rel = records[number], where[number]
            if skip_after is not None and rec["ctime"] is not None and rec["ctime"] >= skip_after:
                report["skipped_new"] += 1
                continue
            if args.only_prefix and not any(rel.startswith(p) or rel.startswith("_orphans/") for p in args.only_prefix):
                report["skipped_prefix"] += 1
                continue
            if rel.startswith("_orphans/"):
                report["orphans"] += 1
            if rel in done:
                continue
            if rec["data"] is None:
                report["no_data"].append(rel)
                continue
            if not rec["data"]["resident"] and rec["data"]["compressed"]:
                report["compressed"].append(rel)
                continue
            runs = None if rec["data"]["resident"] else file_runs(rec)
            if not rec["data"]["resident"] and runs is None:
                report["bad_runs"].append(rel)
                continue
            status = "damaged" if runs and overlaps(runs, ranges) else "ok"
            if status == "damaged":
                report["damaged"].append(rel)
            dst = os.path.join(args.out, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                with open(dst + ".part", "wb") as handle:
                    size, digest = read_file(dev, rec, cluster, handle)
                if rec["mtime"] is not None:
                    os.utime(dst + ".part", ns=(rec["mtime"], rec["mtime"]))
                os.replace(dst + ".part", dst)
            except (OSError, ValueError) as error:
                report["errors"].append(f"{rel}: {error}")
                continue
            pending.append((rel, dst, size, digest, status))
            report["files"] += 1
            report["bytes"] += size
            if len(pending) >= 1000:
                settle()
            if count % 5000 == 0:
                print(f"{count}/{len(files)}, {report['files']} copied, {report['bytes'] / 1e9:.1f} GB, "
                      f"{len(report['damaged'])} damaged, {len(report['errors'])} errors, {time.time() - started:.0f} s",
                      flush=True)
        settle()
    manifest.close()
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}
    summary["seconds"] = round(time.time() - started)
    out = {"summary": summary, **{k: v[:2000] for k, v in report.items() if isinstance(v, list)}}
    with open(args.report, "w") as handle:
        json.dump(out, handle, indent=1)
    print(json.dumps(summary), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("scan", "extract"))
    parser.add_argument("--device", required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--out")
    parser.add_argument("--manifest")
    parser.add_argument("--report")
    parser.add_argument("--damaged")
    parser.add_argument("--cluster", type=int, default=4096)
    parser.add_argument("--mft-offset", type=int, help="byte offset of the MFT start (boot sector MFT LCN x cluster)")
    parser.add_argument("--skip-created-after")
    parser.add_argument("--only-prefix", action="append")
    args = parser.parse_args(argv)
    if args.mode == "scan":
        scan(args)
    else:
        if os.path.realpath(args.out).startswith("/media") or os.path.realpath(args.out).startswith("/dev"):
            sys.exit("output must be on the hard disk")
        extract(args)


if __name__ == "__main__":
    main()
