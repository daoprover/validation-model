"""Copy the graph cache (cache_v4/v1_fanout100_seed42) from the hard disk to the USB SSD and verify it.

The source is only read. Every file is copied in inode order (close to on-disk order on ext4), hashed
(BLAKE2b) from the bytes read off the hard disk, fsynced on the SSD, dropped from the page cache and read
back from the SSD; the two hashes must match. index.pkl is copied last, so a partial copy has no index and
cannot be used by GraphCache. A manifest (name, size, hash) and a JSON report are written; re-running skips
files whose SSD copy already has the right size and hash in the manifest.

    copy_cache_ssd.py --listing listing.pkl --src DIR --dst DIR --manifest m.tsv --report r.json
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time

CHUNK = 1 << 20


def hash_file(path, drop=False):
    digest = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as handle:
        if drop:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        while True:
            block = handle.read(CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def copy_one(src, dst):
    """Copy src to dst through a .part file; return (size, hash of the bytes read from src)."""
    digest = hashlib.blake2b(digest_size=16)
    part = dst + ".part"
    size = 0
    with open(src, "rb") as inp, open(part, "wb") as out:
        while True:
            block = inp.read(CHUNK)
            if not block:
                break
            digest.update(block)
            out.write(block)
            size += len(block)
        out.flush()
        os.fsync(out.fileno())
    os.replace(part, dst)
    return size, digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--listing", required=True)
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)

    rows = pickle.load(open(args.listing, "rb"))  # (name, inode, size)
    names = {name for name, _, _ in rows}
    if "index.pkl" not in names:
        sys.exit("listing has no index.pkl")
    if os.path.realpath(args.src) == os.path.realpath(args.dst):
        sys.exit("source and destination are the same")
    os.makedirs(args.dst, exist_ok=True)

    done = {}
    if os.path.exists(args.manifest):
        for line in open(args.manifest):
            name, size, digest = line.rstrip("\n").split("\t")
            done[name] = (int(size), digest)

    skip = {"config.json"}  # GraphCache rewrites it on open; copied after the index for completeness
    order = sorted((r for r in rows if r[0] not in skip and r[0] != "index.pkl" and not r[0].endswith((".tmp", ".part"))),
                   key=lambda r: r[1])
    order += [r for r in rows if r[0] == "index.pkl"] + [r for r in rows if r[0] == "config.json"]

    started = time.time()
    copied = bytes_copied = mismatches = 0
    problems = []
    with open(args.manifest, "a") as manifest:
        for count, (name, _, listed_size) in enumerate(order, 1):
            src, dst = os.path.join(args.src, name), os.path.join(args.dst, name)
            if name in done and os.path.exists(dst) and os.path.getsize(dst) == done[name][0]:
                continue
            size, digest = copy_one(src, dst)
            if size != listed_size:
                problems.append({"name": name, "problem": "size changed since listing", "listed": listed_size, "read": size})
            back = hash_file(dst, drop=True)
            if back != digest:
                mismatches += 1
                problems.append({"name": name, "problem": "read-back hash differs"})
                os.replace(dst, dst + ".bad")
                continue
            manifest.write(f"{name}\t{size}\t{digest}\n")
            copied += 1
            bytes_copied += size
            if count % 5000 == 0:
                manifest.flush()
                elapsed = time.time() - started
                print(f"{count}/{len(order)} files, {bytes_copied / 1e9:.1f} GB, {bytes_copied / 1e6 / max(elapsed, 1):.0f} MB/s, "
                      f"{count / max(elapsed, 1):.0f} files/s, {mismatches} mismatches", flush=True)

    # Final check: every listed file is in the manifest and present on the SSD with the listed size.
    manifest_rows = {}
    for line in open(args.manifest):
        name, size, digest = line.rstrip("\n").split("\t")
        manifest_rows[name] = (int(size), digest)
    missing = [n for n, _, _ in order if n not in manifest_rows or not os.path.exists(os.path.join(args.dst, n))]
    wrong_size = [n for n, _, s in order if n in manifest_rows and manifest_rows[n][0] != s and n != "config.json"]
    report = {
        "src": args.src, "dst": args.dst, "files_listed": len(order), "files_in_manifest": len(manifest_rows),
        "copied_this_run": copied, "bytes_this_run": bytes_copied, "seconds": round(time.time() - started),
        "readback_mismatches": mismatches, "missing": missing[:50], "n_missing": len(missing),
        "wrong_size": wrong_size[:50], "n_wrong_size": len(wrong_size), "problems": problems[:50],
        "index_pkl_hash": manifest_rows.get("index.pkl", (None, None))[1],
        "passed": not missing and not wrong_size and not mismatches and not problems,
    }
    with open(args.report, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: report[k] for k in ("files_listed", "files_in_manifest", "n_missing", "n_wrong_size",
                                             "readback_mismatches", "passed", "seconds")}), flush=True)
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
