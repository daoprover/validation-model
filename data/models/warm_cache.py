"""Read every file of a directory once, in inode order, so it lands in the page cache."""
import os, sys, time
d = sys.argv[1]
entries = sorted((e.inode(), e.path) for e in os.scandir(d) if e.is_file())
t = time.time(); total = 0
for i, (_, p) in enumerate(entries):
    with open(p, 'rb', buffering=0) as f:
        while chunk := f.read(1 << 20):
            total += len(chunk)
    if i % 20000 == 0:
        print(f"{i}/{len(entries)} files, {total/1e9:.1f} GB, {time.time()-t:.0f}s", flush=True)
print(f"done: {len(entries)} files, {total/1e9:.1f} GB in {time.time()-t:.0f}s", flush=True)
