"""Back up the author's files from the (read-only mounted) USB SSD to the hard disk before it is reformatted.

The NTFS volume has a damaged directory: readdir returns the same entry over and over and the entry cannot be
opened. So the walk never trusts a listing: every directory's names are de-duplicated, a listing that repeats
a name or passes MAX_ENTRIES is cut and reported, and every unreadable entry is recorded (bounded) instead of
printed. Files are hashed while read, written under --dst, fsynced, dropped from the page cache and read back;
the hashes must match. mtimes are kept. Our own cache copy (validation-model/cache_v4) and Windows' System
Volume Information are skipped. Re-running skips files already in the manifest.

    backup_ssd.py inventory --src /media/sempai/data --report inv.json
    backup_ssd.py copy --src /media/sempai/data --dst DIR --manifest m.tsv --report r.json
"""
import argparse
import hashlib
import json
import os
import sys
import time

SKIP = {"validation-model/cache_v4", "System Volume Information"}
MAX_ENTRIES = 2_000_000
CHUNK = 1 << 20


def walk(src, problems):
    """Yield (relative path, size, mtime_ns) of regular files; directory damage goes to problems."""
    stack = [""]
    while stack:
        rel = stack.pop()
        if rel in SKIP:
            continue
        path = os.path.join(src, rel)
        seen = set()
        try:
            with os.scandir(path) as it:
                for count, entry in enumerate(it):
                    if entry.name in seen:
                        problems.append({"dir": rel, "problem": f"listing repeats {entry.name!r} after {count} entries; listing cut"})
                        break
                    if count >= MAX_ENTRIES:
                        problems.append({"dir": rel, "problem": f"more than {MAX_ENTRIES} entries; listing cut"})
                        break
                    seen.add(entry.name)
                    child = os.path.join(rel, entry.name) if rel else entry.name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(child)
                        elif entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            yield child, st.st_size, st.st_mtime_ns
                        else:
                            problems.append({"path": child, "problem": "not a regular file or directory"})
                    except OSError as error:
                        problems.append({"path": child, "problem": f"stat: {error.strerror}"})
        except OSError as error:
            problems.append({"dir": rel, "problem": f"scandir: {error.strerror}"})


def hash_file(path, drop=False):
    digest = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as handle:
        if drop:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_one(src, dst, mtime_ns, fsync=True):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    digest = hashlib.blake2b(digest_size=16)
    part = dst + ".part"
    size = 0
    with open(src, "rb") as inp, open(part, "wb") as out:
        for block in iter(lambda: inp.read(CHUNK), b""):
            digest.update(block)
            out.write(block)
            size += len(block)
        out.flush()
        if fsync:
            os.fsync(out.fileno())
    os.utime(part, ns=(mtime_ns, mtime_ns))
    os.replace(part, dst)
    return size, digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("inventory", "copy"))
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst")
    parser.add_argument("--manifest")
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    problems, started = [], time.time()
    files = list(walk(args.src, problems))
    report = {"src": args.src, "files": len(files), "bytes": sum(f[1] for f in files),
              "by_top": {}, "n_problems": len(problems), "problems": problems[:200]}
    for rel, size, _ in files:
        top = "/".join(rel.split("/")[:2])
        entry = report["by_top"].setdefault(top, [0, 0])
        entry[0] += 1
        entry[1] += size
    if args.mode == "copy":
        if os.path.realpath(args.dst).startswith(os.path.realpath(args.src)):
            sys.exit("destination inside the source")
        done = {}
        if os.path.exists(args.manifest):
            for line in open(args.manifest):
                rel, size, digest = line.rstrip("\n").split("\t")
                done[rel] = int(size)
        copied = failed = mismatches = 0
        pending, pending_bytes = [], 0

        def settle():
            # One sync for the batch (dirty pages written), then each file is dropped from the page cache and
            # read back from the disk; only matching files enter the manifest.
            nonlocal copied, mismatches, pending_bytes
            os.sync()
            for rel_, dst_, written_, digest_, size_ in pending:
                if hash_file(dst_, drop=True) != digest_ or written_ != size_:
                    mismatches += 1
                    problems.append({"path": rel_, "problem": "read-back hash or size differs"})
                    os.replace(dst_, dst_ + ".bad")
                    continue
                manifest.write(f"{rel_}\t{written_}\t{digest_}\n")
                copied += 1
            manifest.flush()
            pending.clear()
            pending_bytes = 0

        with open(args.manifest, "a") as manifest:
            for n, (rel, size, mtime_ns) in enumerate(files, 1):
                dst = os.path.join(args.dst, rel)
                if done.get(rel) == size and os.path.exists(dst) and os.path.getsize(dst) == size:
                    continue
                try:
                    written, digest = copy_one(os.path.join(args.src, rel), dst, mtime_ns, fsync=False)
                except OSError as error:
                    failed += 1
                    problems.append({"path": rel, "problem": f"copy: {error.strerror}"})
                    continue
                pending.append((rel, dst, written, digest, size))
                pending_bytes += written
                if len(pending) >= 1000 or pending_bytes >= 2 << 30:
                    settle()
                if n % 2000 == 0:
                    manifest.flush()
                    print(f"{n}/{len(files)} files, {failed} failed, {mismatches} mismatches, {time.time() - started:.0f} s", flush=True)
            settle()
        in_manifest = set()
        for line in open(args.manifest):
            in_manifest.add(line.split("\t", 1)[0])
        missing = [rel for rel, _, _ in files if rel not in in_manifest]
        report.update({"dst": args.dst, "copied_this_run": copied, "failed": failed, "readback_mismatches": mismatches,
                       "n_missing": len(missing), "missing": missing[:200], "n_problems": len(problems),
                       "problems": problems[:200], "passed": not missing and not mismatches})
    report["seconds"] = round(time.time() - started)
    with open(args.report, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("problems", "missing")}), flush=True)


if __name__ == "__main__":
    main()
