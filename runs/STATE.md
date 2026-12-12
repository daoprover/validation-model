# Run state — paper re-validation

Updated: 2026-12-12 ~03:30 (session 2, orchestrator). Plan: `paper_run/Run plan (executed).md` (v1.1, C1–C40).
Decisions: `runs/DECISIONS.md`, including the author's clarifications ("Accept all defaults", 2026-12-05). Live queue: `runs/QUEUE.md`.

## How to continue (any new session)

1. Check `findmnt /mnt/mydrive` and `systemctl --user status paper-queue`. The unit is enabled and linger is on, so it starts again after a reboot.
2. Read this file, `runs/QUEUE.md`, `runs/queue_status.tsv`, the tail of `runs/RUNLOG.csv`, `runs/queue_runner.log` and `runs/logs/<run_id>.log`.
3. Add GPU or disk-heavy jobs only by appending lines to `runs/gpu_queue.txt`: 8 tab-separated fields, see `scripts/queue_runner.py`, and generate them with a script such as `scripts/queue_batch2.py`.
   - Pause: `touch runs/queue.pause`.
   - Skip a job: `touch runs/queue.skip.<run_id>`.
4. Code trees:

| Tree | Git ref | Contents |
| --- | --- | --- |
| `../vm-frozen` | tag `paper-baseline-2026-12` (531a763) | published training code |
| `../vm-run-w1b` | tag `paper-run-2026-12-w1b` (275f281) | harness + meta pass |
| `../vm-run-w2` | tag `paper-run-2026-12-w2` (b50dd69) | batch 2: as-of transforms and exact pass, 2024 GINE, LR/RF, seed tools |
| `../vm-dev` tag `paper-run-2026-12-w3d` | eea2670 | `report/seed_means.py` (n = 3 means) |
| `../vm-dev` | branch `paper-run-dev` | development; commit and tag before any run uses it (C38) |

   Jobs run with the main repo as working directory and call a tree's files by absolute path.
5. The queue runner records the code tree's commit from the first `/home/sempai/Projects/vm-*` path in the command. That fix took effect only after a runner restart. Jobs started before the restart log the main repo's commit. True commit of `meta_w1b_20261205`: vm-run-w1b@275f281.

## Done

- **Step 0:**
  - preflight passed;
  - checksums in `runs/CHECKSUMS.txt`;
  - baseline commit 531a763, tagged;
  - paper snapshot `reports/paper_snapshot.md` (SHA-256 e24f885d…3b48);
  - DECISIONS committed;
  - v_12_1 checkpoint check passed.
- **Cross-validation:** done. `reports/xval/`; the executed plan; Work report steps 0–1.
- **Author gates:** answered ("Accept all defaults"). Recorded in DECISIONS.md and in §11 of the executed plan.
- **W5 harness:** `evaluation/revalidate.py`, `metrics.py`, `bootstrap.py`, `rescore_identity.py`; 10 tests.
  - The acceptance gate passes exactly (`reports/gate.csv`): e_8_1 0.8617106 / 0.9554762 / 3,859 / 332; e_6_1 0.8356400; e_7_0 0.8476125; GINE v_12_0 0.8472430.
  - Checked independently with sklearn on the stored e_8_1 scores.
- **W1:**
  - `reports/w1_facts.json` (36 entries), `runs/RUN_INDEX.csv` (128 rows), `reports/appendix_draft.md`, `reports/w1_components.json`;
  - largest component: 16.1% of test, 20.8% of validation, so Louvain is the cluster unit.
- **W2, W3, W4 code** in tag w2 (176 tests pass). W4 outputs are in `reports/w4/`: Table 16 for e_8_1, the dry run, the 2024 GINE appendix note and the BitcoinHeist design.

## Done on 2026-12-06 (morning)

- **GINE as-of v_12_1** (approximate table) finished at 06:12 after 43 epochs; best epoch 32, validation AP 0.8469.
- **Meta pass** done in 34 min. All checks pass: family counts match split_report, and the stored no-overlap set (7,963) reproduces.
  - Outputs: `runs/graph_meta.npz` and the feature exports.
- **Identity checks:**
  - **GNN:** the 1e-6 tolerance failed, so a second stage compared against a frozen re-score. It shows GPU non-determinism, not a code change (frozen vs stored 1.37e-6; dev vs frozen 1.07e-6; ΔAP 6e-8). `runs/checks/identity_w2.ok` is written.
  - **Trees:** v_10_0 retrained from the export is bit-identical to the stored scores.
- **Exact as-of pass** (2 h 17 min) is valid:
  - all 351,501 graphs answered at their exact height;
  - the end checks equal the tip tables;
  - 0 mismatches in 2.8M sampled rows.
  - Exact exports v4a_exact and v5a_exact are written.
- **Decision 0.4 is MATERIAL** (`reports/decision_0_4.json`): v_12_1 validation AP is 0.8469 on the approximate table vs 0.8405 on the exact one. So GINE v_12_2 is retrained on the exact table.
  - Reliance check: replacing the rate column with its mean drops validation AP to 0.752, so the approximate table leaked the tip rate.
- **Harness, published models** (`reports/results_existing_legacy*`): with Louvain intervals every published comparison holds.
  - e_8_1 − e_8_0: +0.0008 [0.0001, 0.0015] with Louvain; the component interval crosses 0.
  - e_6_1 − e_6_0: −0.0070.
- **Number diff** (`reports/paper_number_diff.csv`): 736 numbers, 18 changed, none of them headline. Also `claims_to_recheck.md` and `check_closure_draft.md`.
  - Combiners reproduce 0.8612–0.8620 (`reports/combiners_e_8_1.json`).
  - Figure data are in `reports/figure_data/`.
  - Era probe: R² 0.74–0.83 for predicting the year from features.
- **Trees and baselines** (`reports/results_baselines_trees_*`), test AP:
  - exact v4a 0.8346 vs approximate v4a 0.8290;
  - exact v5a 0.8384 vs tip v5 0.8424;
  - e_6_1x 0.8395 and e_7_0a 0.8434 vs e_7_0 0.8476;
  - logistic regression 0.40 / 0.63 / 0.58 (v1 / v5 / v4a);
  - random forest 0.755 / 0.826 / 0.816 (v1 / v5 / v4a);
  - BitcoinHeist Tier 1 0.48–0.53.
- The dev branch is merged into the main branch (33c14e7), so all configs resolve from the main checkout.

## Outage on 2026-12-06

- The machine was off from about 12:00 to 16:07, then rebooted five times between 16:07 and 16:14.
- The queue came back on its own: 2024 GINE (b) resumed from epoch 6.
- At 16:17 the orchestrator stopped 2024 GINE (b) (rc 143) and re-queued it as `gine2024_v_13_1_s42_r3`, after SAGE+AE v_12_2, so the as-of networks that decide the headline run first.
  - It learns slowly: validation AP 0.616 at epoch 6, about 22 min per epoch, cap 60.
- The author chose the full plan (about 7 days) over the minimum path.
- The CPU batches died: W3 subsample is 1/4 done and W5 generalisation 20/33. Both agents were resumed to finish them.

## Done on 2026-12-06 (evening)

- **W5 round 4** (commit f40ab0b; scripts vm-dev d109a13): all 33 generalisation / LOSO tree jobs done.
  - `reports/generalisation.json`, `reports/loso.json`, manifest `data/models/paper/generalisation/manifest.json`.
  - Forward in time: pre-cut training (arm B) loses 0.24–0.31 AP on late test; the size-matched arm C nearly matches arm A, so the loss comes from time, not training-set size.
  - LOSO: an unseen source costs 0.22–0.46 AP; Real-CATS recall at the held-out threshold falls to 0.004–0.011.
  - Spot check: arm A v1 at the 2020 cut recomputed from stored scores = 0.6142200 (exact).
- **W3** (scripts vm-dev 9569d98):
  - `reports/w3_subsample.json`: 5 draws of 80% of the train Louvain groups. Test AP: v1 0.757 ± 0.004, v3 0.808 ± 0.002, v4a_exact 0.828 ± 0.001, v5 0.838 ± 0.002. The ranking holds in every draw. Group resampling moves AP 2–7 times more than the tree seed.
  - Exact-tree seeds (s42/43/44), test AP mean ± SD: v_17_0 0.8336 ± 0.0009, v_17_2 0.8373 ± 0.0011 (recomputed: exact), v_17_1 0.8298, v_17_3 0.8328. Export twins v_10_2e/v_10_3e are bit-identical to v_10_2/v_10_3 at seed 42.
  - The interrupted v3 subsample left an empty `data/models/paper/w3_subsample/v3` (kept); the re-run is `v3_r2`.
- `runs/RUNLOG.csv` had 1,755 NUL bytes (lines 75–77) from the power cut. No rows were lost: every finished job in both status files has a row. The NULs were stripped; the damaged copy is kept as `runs/RUNLOG.csv.nul-20261206`.
- `runs/graph_meta.npz` is not in git (32 MB); its SHA-256 is in `runs/checks/graph_meta.sha256`.

## Second outage on 2026-12-06

- Clean system shutdown at 18:31, back at 22:42 (about 4 h 10 min lost).
- The queue resumed GINE v_12_2 from its checkpoint at epoch 5; the best validation AP so far is 0.7948, at epoch 4.

## 2026-12-07

- **GINE as-of v_12_2** (exact table) is done at 11:36: 43 epochs, best epoch 32, validation AP 0.8406. Scored: `data/models/v8/gine_asof/v_12_2/scores_{valid,test}.npz`.
- SAGE+AE v_12_2 started at 11:36 (epoch 18 at 17:47, about 20 min per epoch).
- USB SSD (`sdb1`, NTFS, author's files kept) is mounted at `/mnt/ssd` but links at USB 2.0 (480 Mbit/s, 44 MB/s), so it is not used. If it reaches 10 Gbit/s: copy cache_v4 to a new folder in one disk slot, verify it against the HDD, point only later GNN configs at it, and run an identity re-score. The HDD cache is never changed.
- Root disk: 5.5 GB free.

## Done on 2026-12-07/08

- **GINE as-of v_12_2** (exact table): done 2026-12-07 11:36; best epoch 32; validation AP 0.8406, test 0.8385.
- **SAGE+AE as-of v_12_2:** done 2026-12-08 03:42; best epoch 38; validation 0.8401, test 0.8435.
- **Ladder configs:** GINE member = v_12_2. Tag `paper-run-2026-12-w3` (694240a), merged into main.
- **Ladder harness run:** `harness_ladder_group_oof_20261208` (47 min) → `reports/results_ladder_group_oof*`, spec `reports/specs/ladder.json`.
- **Decision 0.1:**
  - rule committed before the output (vm-dev 0cc3945, `report/select_fresh.py`);
  - output `reports/decision_0_1.json`;
  - best out-of-fold validation AP: e_8_6 (0.8562); equivalent: e_8_4, e_8_5;
  - **chosen: e_8_5** (7 members); same choice with components.
  - Test, seed 42: e_8_5 0.8545 vs e_8_1 0.8617 (−0.0072 [−0.0097, −0.0048]).
- **As-of seed configs:** tag `paper-run-2026-12-w3b` (dac857f), worktree `../vm-run-w3b`; code identical to w2 (only report scripts and configs differ).
  - 4 GPU jobs inserted after the tip seeds and before placement (queue backup `runs/gpu_queue.txt.bak-20261208-0840`).
- **Draft Results report:** `reports/Results report.md` (provisional, seed 42).

## SSD cache copy (2026-12-08 evening)

- **Why:** with the cache on the HDD the GNN jobs were disk-bound (GPU 10%, IO pressure ~60% full, about 16 MB/s of random reads). At 19:23 the author re-plugged the USB SSD; it now links at 5 Gbit/s (bus 2 port 3, UAS) and is auto-mounted at `/media/sempai/data` (ntfs3, uid 1000; `sdc1`, label "data"). The author's folders (`validation-model/pilot`, `validation-model/v2`) are untouched. `/mnt/ssd` is no longer mounted.
- **Copy:** `scripts/copy_cache_ssd.py`, unit `cache-ssd-copy` (log `runs/logs/cache_ssd_copy.log`). It reads 514,950 files / 72.7 GB of `cache_v4/v1_fanout100_seed42` in inode order, hashes the bytes read from the HDD, writes to `/media/sempai/data/validation-model/cache_v4/v1_fanout100_seed42`, fsyncs, drops the page cache and re-reads the SSD file; the hashes must match. index.pkl is copied last. Listing and manifest: `/mnt/mydrive/validation-model/paper_run/cache_ssd/`. Report: `runs/checks/cache_ssd_copy.json`. Re-running resumes from the manifest. The HDD cache is only read.
- **Configs:** tag `paper-run-2026-12-w3c` (vm-dev ece7f5b), worktree `../vm-run-w3c`: w3b plus `*_ssd.json` twins whose only change is `dataset.cache_dir` (`scripts/make_ssd_configs.py` asserts it). Code is identical to w3b (= w2 outside report/).
- **Queue:** `scripts/queue_ssd.py --apply` skipped the 11 pending GNN jobs and appended `<run_id>_ssd` twins in the same order (backup `/mnt/mydrive/validation-model/paper_run/cache_ssd/gpu_queue.before_ssd_20261208.txt`). Every twin starts with a guard: the SSD is mounted, its index.pkl exists, and `runs/checks/cache_ssd.ok` exists. So after a reboot before the SSD is mounted (it auto-mounts only at the author's login) the jobs fail fast instead of building a cache on the root disk. Re-queue them after mounting.
- **Identity (C38):** first job `ident_ssd_gine_v_12_0_20261208` re-scores GINE v_12_0 validation from the SSD with the w3c config and compares with the stored scores (atol 1e-5, |dAP| <= 1e-6, the stage-2 rule); only then does it write `runs/checks/cache_ssd.ok`.
- **Pause:** `runs/queue.pause` was set at 19:26 so the copy has the HDD alone after `gine2024_v_13_1_s42_r3` ends. A shell watcher removes it when the copy report passes. If the copy fails, the queue stays paused: read the report, re-run the copy unit (it resumes), then remove the pause.
- **Two GPU lanes (2026-12-08):** the GPU is an RTX 4070 (12 GB); one GNN job used about 2 GB and 10% of it. `scripts/queue_runner.py` now has lanes (env `QUEUE_LANE`; `runs/lanes.tsv` maps run_id -> lane, unlisted = A; `runs/queue.pause.<lane>` pauses one lane; old runner kept at `/mnt/mydrive/validation-model/paper_run/cache_ssd/queue_runner.before_lanes.py`).
  - Lane A (`paper-queue`): identity check, 2024 GINE (a), the 4 tip seeds. Lane B (`paper-queue-b`, log `runs/queue_runner_b.log`, enabled; ExecStartPre waits for `runs/checks/cache_ssd.ok`): the 4 as-of seeds, then placement (i), (ii), so the author's order (as-of seeds before placement) is kept.
  - A shell watcher restarts lane A's runner (new code) once the copy has passed and `gine2024_v_13_1_s42_r3` has ended, removes `runs/queue.pause` and starts lane B. `runs/queue.pause.B` stays until one SSD epoch of a single job is timed; then remove it if the GPU/SSD have room, and compare steps/s with one and two jobs.
  - Never move a job between lanes while it runs (a runner resumes only its own lane's "running" jobs).
  - Training times of jobs that share the GPU are not comparable with Paper ^e2 ("7–9 hours", "about 8 minutes per epoch"); the Work report must say which runs overlapped (runs/RUNLOG.csv start/end).
- Root disk: 3.5 GB free (none of it is ours: ~/Downloads 147 GB, ~/.cache 6.3 GB). Watch it.

### SSD copy failed (2026-12-08 19:50-19:59); back on the HDD

- At 19:50 the kernel's ntfs3 driver logged a WARNING (fs/ntfs3/run.c:388, run_add_entry, during inode writeback updating the parent directory index) for the SSD directory `validation-model/cache_v4/v1_fanout100_seed42` (ino 0x6fff3). At 19:58:59 it logged `mi_enum_attr` / `ni_find_attr` errors on that directory and refused new files there (EINVAL on create). The copy stopped after 376,145 of 514,950 files, all verified by read-back (`/mnt/mydrive/validation-model/paper_run/cache_ssd/manifest.tsv`); `runs/checks/cache_ssd_copy.json` was never written, so `cache_ssd.ok` does not exist and nothing ever read the SSD copy.
- Since 19:59 nothing writes to the SSD. The partial folder is left as it is (deleting it is the author's call; the volume should first be checked, e.g. Windows `chkdsk`, or `sudo ntfsfix -n /dev/sdc1` read-only). The author's folders `pilot/` and `v2/` are in other directories.
- Queue: the `_ssd` jobs and `ident_ssd_gine_v_12_0_20261208` are skipped. The original HDD commands are re-queued as `<run_id>_hdd` in the same order, one lane (unlisted in lanes.tsv = lane A). `paper-queue-b` is disabled and stopped; `runs/queue.pause.B` stays. Lane A's runner was restarted with the lane code at 20:00 while idle. `gine2024_v_13_0_s42_20261206_hdd` started at 20:01.
- `gine2024_v_13_1_s42_r3` finished at 19:45 (rc 0).
- Timing is back to the HDD estimate: the queue ends around 2026-12-15/16.

### SSD reformat as ext4 (author's choice, 2026-12-08 ~20:10)

- Before formatting, the author's files are backed up. A `du` on the SSD looped on `validation-model/pilot/extras` and filled the root disk with its output for a moment (output file removed at once; training unaffected). The SSD is now mounted **read-only** (`udisksctl`, 20:12).
- `pilot/extras` (NTFS ino 0x3f3ed) has a damaged index: ntfs3 lists 13,762 entries it cannot stat (`ni_find_attr`), and scandir now fails with EINVAL. Unknown whether the damage predates today (the volume was "dirty" on 2026-12-07 morning) or came from ntfs3. Windows chkdsk may recover it; ask the author before formatting.
- Inventory `/mnt/mydrive/ssd_backup_20261208/inventory.json`: 80,313 readable files, 132.2 GB (pilot 69,073 files / 131.2 GB, v2 11,238 / 0.97 GB, bootTel.dat, one $RECYCLE.BIN file); our cache copy and System Volume Information skipped.
- Backup: `scripts/backup_ssd.py copy`, unit `ssd-backup`, to `/mnt/mydrive/ssd_backup_20261208/files/` with a read-back hash check; manifest and `backup.json` beside it. Re-running resumes.
- Format plan (author runs it, needs sudo), only after the backup passes and the author decides about `pilot/extras`: unmount, `mkfs.ext4 -L data -m 0 -E root_owner=1000:1000 /dev/sdc1`. The label "data" keeps the mount point `/media/sempai/data`, so the w3c `_ssd` configs work unchanged; then copy the cache again, identity check, re-queue the `_ssd` twins under new ids.

- 20:21: the backup verified each file with its own fsync, too slow on the busy HDD; it now syncs and reads back in batches (1,000 files or 2 GB), unit `ssd-backup2`. Even so the read-back crawls while training saturates the HDD, so at 20:27 `runs/queue.pause` was set and a shell watcher stops `paper-queue` once `gine2024_v_13_0_s42_20261206_hdd` has written its epoch-0 `last.pt` (it resumes from there). When `backup.json` passes, the watcher removes the pause and starts `paper-queue` again; if not, the queue stays stopped. **Do not format the SSD until `backup.json` says passed.**

- **20:28: the SSD was formatted as ext4 (label "data") before the backup finished.** Backed up and verified: 3,000 files (2,999 from `validation-model/v2/cache`, an old graph cache of the v2/v3 configs, plus bootTel.dat) in `/mnt/mydrive/ssd_backup_20261208/files/`. **Not backed up:** `validation-model/pilot` (69,073 files, 131.2 GB: build_manifest.json, cache, extras, graphs.pkl, hop15, hop2, scan, selection.json, stats.pkl), the rest of `validation-model/v2` (~8,200 files), one $RECYCLE.BIN file. `backup.json` was never written (unit stopped).
  - The USB bridge does not support discard (`lsblk -D`: DISC-GRAN 0), so mkfs did not TRIM; most NTFS data blocks are probably still on the device. Recovery (e.g. testdisk from the NTFS backup boot sector at the end of the partition, or photorec carving, copying out to the HDD) is the author's decision and needs sudo/installs. **Until the author decides: do not mount the ext4 SSD** (mounting starts ext4lazyinit, which zeroes the inode tables across the disk) and write nothing to it. The cache copy to the SSD is on hold.
  - `runs/queue.pause` removed and the pause watcher stopped; `gine2024_v_13_0_s42_20261206_hdd` keeps training on the HDD.

- 20:45 `scripts/ssd_recover.sh` (author, sudo): SSD set read-only in the kernel (`/sys/class/block/sdc{,1}/ro` = 1 until replug); the NTFS backup boot sector is valid (`/mnt/mydrive/ssd_backup_20261208/recovery/backup_bootsector.bin`); read-only dm view `/dev/mapper/ssd_ntfs_ro` exists, but ntfs-3g could not mount it. Reason: the MFT starts at cluster 4 (16 KiB), exactly where mkfs.ext4 wrote its superblock and group-descriptor tables (`partition_head_64k.bin` shows ext4 descriptors from 16 KiB). The first MFT records (system files, root directory, the earliest files) are overwritten; later records are probably intact. MFTMirr is at 465.76 GiB (middle of the disk, where ext4 also puts its journal). Next possible step: a read-only raw scan for MFT records (needs read access to /dev/sdc1, e.g. a temporary ACL by the author) — author's decision; the pilot data can also be rebuilt with `index/pilot.py`.

- 20:49: the SSD was replugged (now `/dev/sdb`); the kernel read-only flag was lost and udisks mounted the new ext4 **read-write at 20:49:33**, which starts ext4lazyinit (zeroing inode tables). Unmounted by `udisksctl` at 20:51:46 (2 min 13 s). The zeroed groups can be read from the ext4 group descriptors (ITABLE_ZEROED) once the SSD is readable. The old dm view `/dev/mapper/ssd_ntfs_ro` points at the vanished `sdc1` (remove with `sudo dmsetup remove ssd_ntfs_ro` and `sudo losetup -D`-style cleanup later).
- Scanner `scripts/ntfs_raw_recover.py` (scan / extract, read-only; record numbers from NTFS 3.1 headers or from the position in the MFT, `--mft-offset 16384` for this volume) recovered 403/403 files with paths and contents from a test image with the MFT start wiped. Waiting for the author to run `sudo blockdev --setro /dev/sdb /dev/sdb1 && sudo setfacl -m u:sempai:r /dev/sdb1`.

- 20:55 author: `blockdev --setro` + read ACL on `/dev/sdb1`. ext4 layout: `recovery/dumpe2fs.txt`, journal extents `recovery/journal_extents.txt`; 275 inode tables zeroed (groups of the first flex groups), blocks 0-9371 used.
- 21:35 scan done (41 min, `recovery/scan.log`, table `recovery/records.pkl`): 794,489 records, 2,141 extension records. The volume's records have no stored number (old header), so numbers come from the position; checked: the 21 records that do store one match exactly, and every parent reference resolves except to 4 lost early directories: #5 root, #11 $Extend, #27 = `validation-model`, #30 = `validation-model/v2/cache/v1_fanout100_seed42` (332,390 files; path confirmed by the 3,000-file backup). The MFT runs 16 KiB-448 MiB (records 0-37,471 lost to mkfs/lazyinit) plus a fragment at ~150 GiB (our cache_v4 copy, 376k records).
- Recoverable under `validation-model/pilot`: hop2 17,250 files / 80.6 GB, hop15 17,250 / 26.0 GB, scan 67 / 20.1 GB, cache 34,502 / 4.2 GB, extras 16,849 / 3.8 GB, graphs.pkl, stats.pkl, json files.
- Overwrite map `recovery/overwritten_clusters.txt` (503 ranges, 1.55 GiB): sb+gdt copies, group-0 reserved GDT and used blocks, initialised bitmaps, zeroed inode tables, the zeroed journal (checked). Backup reserved-GDT areas still hold NTFS records, so they are excluded (the first, conservative map is kept as `_v1_conservative`).
- 21:38 extraction (unit `ntfs-extract`, log `recovery/extract.log`) to `/mnt/mydrive/ssd_backup_20261208/recovered/` (orphan dirs `_orphans/27`, `_orphans/30`; rename after checking), skipping files created after 2026-12-08 19:00 (our cache copy). Manifest `recovery/recovered_manifest.tsv`, report `recovery/recovered_report.json` (damaged = overlaps the map). With training on the HDD it ran at ~0.25 MB/s, so at ~21:50 `runs/queue.pause` was set and a shell watcher stops `paper-queue` after the next epoch checkpoint of `gine2024_v_13_0_s42_20261206_hdd` and starts it again (removing the pause) when the extraction ends.

- 22:25 author chose to copy the old v2 cache too (332,390 files, 47.2 GB, ~3 h after pilot). Training paused at 22:01 (epoch-3 checkpoint) and restarts when `ntfs-extract` ends (watcher). Then: check the 2,999 backed-up v2 files against the recovered copies, rename `_orphans/27` -> `validation-model`, `_orphans/30` -> `validation-model/v2/cache/v1_fanout100_seed42`, report.

- 22:36 **overnight chain** `scripts/ssd_overnight.sh` (unit `ssd-overnight`, log `runs/logs/ssd_overnight.log`), on the author's go-ahead ("recover the files, then mount the disk"): waits for `ntfs-extract`; checks the recovery report (0 errors, 0 read-back mismatches) and that the recovered v2 files equal the 2,999 pre-format backups (`runs/checks/ssd_recovery_v2_check.json`); renames `_orphans/27/pilot` -> `recovered/validation-model/pilot` and `_orphans/30` -> `recovered/validation-model/v2/cache/v1_fanout100_seed42`; needs the SSD writable (author: `sudo blockdev --setrw /dev/sdb /dev/sdb1`), mounts it (must be ext4 at /media/sempai/data), copies the HDD cache with read-back check (`paper_run/cache_ssd/manifest_ext4.tsv`, `runs/checks/cache_ssd_copy.json`), runs `scripts/queue_ssd2.py --apply` (12 `_ssd2` jobs, identity first; the `_hdd` twins skipped; `gine2024_v_13_0` resumes from its epoch-3 last.pt), removes both pauses, starts `paper-queue` and enables/starts `paper-queue-b` (two jobs at once). Any failed check: training resumes on the HDD, the SSD is left alone. The earlier pause watcher was replaced by this chain; `paper-queue` stays stopped until the chain ends.

- **2026-12-09 00:32: the overnight chain stopped at check 2; training resumed on the HDD** (lane A: `gine2024_v_13_0_s42_20261206_hdd` from its epoch-3 last.pt; lane B off, `runs/queue.pause.B` kept). The SSD is **not mounted** and untouched (writable since the author's `blockdev --setrw`).
  - Recovery finished 00:30: 418,321 files, 182.3 GB, 0 errors, 0 read-back mismatches, 85 flagged damaged (`recovery/recovered_report.json`). Nothing renamed yet (still `recovered/_orphans/27`, `_orphans/30`).
  - Check 2 failed because its premise was wrong, not because data differ: of the 2,999 pre-format backup files, 56 are identical in the recovery, 0 differ, 2,943 were not recovered. Index check (`runs/checks/ssd_recovery_index_check.json`): the v2 cache index lists 369,640 graphs; 331,394 recovered, **38,246 lost** (their MFT records 4-37,471 were overwritten by mkfs, plus small inode-table ranges). The cache was written in name order and the backup copied the first names of the listing, so 2,943 of the lost are in the backup: **35,303 v2 graphs lost for good** (list `recovery/v2_lost_files.txt`). The pilot cache is complete (34,500/34,500 indexed).
  - **Waiting for the author:** mounting the SSD and copying the training cache overwrites what is left of the NTFS data, so the lost v2 files could no longer be carved from it. Options: (a) accept the loss, then run steps 3-6 of `scripts/ssd_overnight.sh` (rename, mount, copy, `queue_ssd2.py --apply`, two lanes); (b) try carving the lost v2 `.pt` files first (unnamed data; matching them to index keys is uncertain). The v2 cache is an old v2/v3-config cache, not used by the paper run.

- **2026-12-09 morning, author: "Yes, use the SSD"** (accepts the v2 loss). `scripts/ssd_resume.sh` (steps 3-6 of the overnight chain, unit `ssd-resume`, log `runs/logs/ssd_resume.log`): lane A stopped after the 09:08 epoch-27 checkpoint; folders renamed to `recovered/validation-model/pilot` and `recovered/validation-model/v2/cache/v1_fanout100_seed42` (`_orphans/11`, `_orphans/27` remain: $RmMetadata and the empty rest of #27); SSD mounted (ext4, `/media/sempai/data`); cache copied 514,950 files, 0 missing, 0 read-back mismatches, 3,871 s (`runs/checks/cache_ssd_copy.json`; slowed until ~10:00 by a Nautilus zip of `/mnt/mydrive/validation-model`, which the author stopped; the partial `/mnt/mydrive/validation-model.zip`, 132 GB, is the author's and was left alone); `queue_ssd2.py --apply`; both lanes started 10:13.
  - Identity check `ident_ssd2_gine_v_12_0_20261208`: WITHIN_TOLERANCE, max |diff| 1.16e-6, |dAP| 7.7e-8; `runs/checks/cache_ssd.ok` 10:15.
  - Speed from the SSD with two jobs at once: GINE 2024 (a) 49 steps/s (HDD 7.2), as-of GINE s43 17.6 steps/s; GPU ~55 %, 9.1 GB used; SSD ~36 % busy, HDD idle.
  - Cleanup still needing sudo (ask the author): stale `/dev/mapper/ssd_ntfs_ro` and its loop device.

## Final harness run (2026-12-10, done)

- `harness_final_group_oof_20261210` (08:50-10:25, vm-run-w3c, spec `reports/specs/final.json`, 35 models, 35 pairs, group-OOF stacker, Louvain cluster bootstrap n_boot 1000 seed 20261205): `reports/results_final_group_oof{.json,_metrics.csv,_bootstrap.csv}`, artifacts `/mnt/mydrive/validation-model/paper_run/revalidate/final_group_oof`.
- **Headline check passed:** all 17 models shared with the 8 December ladder run are identical (largest absolute difference 0). e_8_1 test AP 0.86171 / AUC 0.95548, e_8_5 test AP 0.85448 / AUC 0.95360, as before.
- n = 3 means (`reports/seed_means.json`, vm-dev tag w3d), test AP mean ± SD: e_8_1 0.8624 ± 0.0011 (AUC 0.9556 ± 0.0005); e_8_5 0.8537 ± 0.0020 (AUC 0.9527 ± 0.0013); GINE v_12_0 0.8445 ± 0.0048; SAGE+AE v_12_0 0.8511 ± 0.0030; GINE v_12_2 0.8384 ± 0.0001; SAGE+AE v_12_2 0.8410 ± 0.0064. Paired e_8_5 − e_8_1: test −0.0086 ± 0.0016, valid −0.0089 ± 0.0011.
- Seed-averaged rows (secondary): e_8_1 test AP 0.8641 / AUC 0.9563; e_8_5 0.8559 / 0.9536.
- Other rows (test AP): placement (i) 0.8149, (ii) 0.8255 (vs GINE v_12_0 −0.0323 / −0.0217); 2024 GINE (a) 0.5954, (b) 0.7158; e_8_5 − e_6_1x +0.0150 [+0.0127, +0.0175], e_8_5 − e_6_1 +0.0188.

## Clean tip-seed retrains (2026-12-11/12, done)

- **Why:** the `_ssd3` tip seeds GINE v_12_0 s43/s44 and SAGE+AE v_12_0 s44 resumed from last.pt files written by the `_ssd2` attempts while CUDA-OOM batches were skipped (GINE s43 epochs 0-1, GINE s44 epochs 0-4, SAGE+AE s44 epoch 0; Work report (final) deviation 3). Author, 2026-12-11: "Yes, retrain them".
- **Configs:** vm-dev fe32648, tag `paper-run-2026-12-w3e`, worktree `/home/sempai/Projects/vm-run-w3e`, merged into this branch (a6388de). New run dirs `data/models/v8/gine/v_12_0_s43c`, `.../gine/v_12_0_s44c`, `.../sage_autoencoder/v_12_0_s44c`; only `meta.version` and `testing.model_path` differ from the `_ssd` configs. The old run dirs are untouched.
- **GPU jobs** (`scripts/queue_clean.py`): `gine_v_12_0_s43c_20261211` (lane A) and `gine_v_12_0_s44c_20261211` (lane B) started 10:10; `sage_ae_v_12_0_s44c_20261211` follows in lane A. Each job fails before scoring unless every epoch has `skipped_batches == 0` (`scripts/check_no_skipped.py`). Two GINE tip networks together peak at ~11.4 GB of 12.3 GB reserved; watch the logs for "out of memory".
- **After them:** unit `after-clean` (`scripts/after_clean.sh`, log `runs/logs/after_clean.log`) waits for all three to be done, then runs `runs/cpu_jobs/final_clean_20261211.tsv`: `seedmean_e_8_1c` (-> `data/models/v8/seedmean/ensemble_e_8_1c_seedmean.json`), `harness_final_clean_group_oof` (spec `reports/specs/final_clean.json` = final.json with the clean seeds; out `reports/results_final_clean_group_oof*`), `seed_means_final_clean` (-> `reports/seed_means_clean.json`). It runs nothing if a retrain fails. If the unit is gone (reboot), run `scripts/cpu_batch.py runs/cpu_jobs/final_clean_20261211.tsv` by hand once the three are done.
- **2026-12-11 results:** all three retrains done, every epoch with 0 skipped batches: GINE s43c done 14:19 (47 epochs, best epoch 36), GINE s44c 14:57 (55, best 44), SAGE+AE s44c 17:11 (57, best 46). `seedmean_e_8_1c` done 17:12. The harness job failed at once (rc 2): its command had `--artifact` without a folder because I built the job line from a truncated printout; seed means failed after it (no input).
- **2026-12-12 01:17, r2:** unit `after-clean-r2` (`scripts/after_clean_r2.sh`, log `runs/logs/after_clean_r2.log`) runs `runs/cpu_jobs/final_clean_r2_20261212.tsv` (harness with `--artifacts .../paper_run/revalidate/final_clean_group_oof`, then seed means), then refreshes the Hugging Face backup (`upload_checkpoints.sh`) and verifies it (`runs/checks/hf_upload_20261212/`). Ends with `HF_VERIFIED` in the log.
- **Done 2026-12-12 02:52:** harness r2 and seed means done; HF upload + check done 02:53 (1,800 files, 14.4 GB, 0 missing, 0 mismatches, `runs/checks/hf_upload_20261212/`). All 29 untouched models identical to the final run. Clean means (`reports/seed_means_clean.json`): e_8_1 test AP 0.8628 ± 0.0012 / AUC 0.9559 ± 0.0005; GINE tip 0.8487 ± 0.0023; SAGE+AE tip 0.8495 ± 0.0023; e_8_5 − e_8_1 −0.0091 ± 0.0031; seed-averaged e_8_1 0.8648 / 0.9566. Both final reports updated (Results report header note, sections 1, 3, 4, 7, 8, 10; Work report step 9, deviations 3 and 5).
- **(was) Then:** check that every model not touched by the retrain is identical to `reports/results_final_group_oof.json`, and update both final reports (e_8_1 seed rows and means, tip-network means, seed-averaged e_8_1, paired differences; drop the caveat).

## Running / queued (2026-12-09 10:20, two lanes, cache on the SSD)

- **2026-12-10 08:43: the GPU queue is empty; every queued network is done and scored** (scores_valid/test.npz in each run dir). Best val AP (epoch): tip seeds GINE s43 0.8486 (44), SAGE+AE s43 0.8503 (45), GINE s44 0.8494 (28), SAGE+AE s44 0.8527 (54); as-of SAGE+AE s44 0.8394 (28); placement (i) `v_14_0` 0.8142 (32), placement (ii) `v_14_1` 0.8270 (32). No further OOM. Next: the CPU steps under "Next" (seed ensembles, n = 3 means, final harness run), then the data-release gate and the reports.

- **19:45 update.** Done on the SSD: `gine2024_v_13_0_s42_20261206_ssd2` (10:50, best val AP 0.5981), `gine_asof_v_12_2_s43` (val AP 0.8422), `sage_ae_asof_v_12_2_s43` (0.8479, epoch 55), `gine_asof_v_12_2_s44` (0.8435); scores in `/mnt/mydrive/validation-model/paper_run/rescore/`. Running: `sage_ae_asof_v_12_2_s44_20261208_ssd2` (lane B, epoch 36 at 19:42).
- **The four tip seeds `_ssd2` failed with CUDA OOM** (10:50-11:34): an as-of network holds ~7.8-8.4 GB, a tip network ~2 GB, the desktop ~1.3 GB, on 11.6 GB. Re-queued as `_ssd3` in lane A (`scripts/queue_ssd3.py`), held by `runs/queue.pause.A`; unit `unpause-a` removes it when `sage_ae_asof_v_12_2_s44` ends. Then lane A runs the tip seeds and lane B the two placement networks (~2 GB each). **Do not pair an as-of network with any other job.**

- Units `paper-queue` (lane A) and `paper-queue-b` (lane B, `QUEUE_LANE=B`, waits for `runs/checks/cache_ssd.ok`); `runs/lanes.tsv` maps jobs to lane B; `runs/queue.pause` stops both, `runs/queue.pause.B` only lane B. Job ids end in `_ssd2`; their `_hdd` and `_ssd` twins are skipped.
- Lane A: `gine2024_v_13_0_s42_20261206_ssd2` (resumed at epoch 28) -> tip seeds `gine_v_12_0_s43`, `sage_ae_v_12_0_s43`, `gine_v_12_0_s44`, `sage_ae_v_12_0_s44`.
- Lane B: as-of seeds `gine_asof_v_12_2_s43`, `sage_ae_asof_v_12_2_s43`, `gine_asof_v_12_2_s44`, `sage_ae_asof_v_12_2_s44` -> placement `gine_v_14_0_s42`, `gine_v_14_1_s42`.
- The SSD must stay plugged in and mounted; the jobs' guard fails (job marked failed) if `/media/sempai/data` is missing. After a reboot udisks does not mount it by itself: `udisksctl mount -b /dev/sdX1` first (check the model is "USB4 SSD DEVICE").

## Superseded queue notes (2026-12-08 20:05, HDD)

- **GPU queue (runs/QUEUE.md), in order:**
  1. `gine2024_v_13_1_s42_r3` (2024 GINE (b)), running since 03:42; on epoch 59 of 60 at 19:15 (about 16 min per epoch). Best validation AP 0.7282 at epoch 49; early stopping (patience 10) or the epoch cap ends it at about 19:30, then it is scored.
  2. `gine2024_v_13_0_s42` (2024 GINE (a))
  3. tip seeds: `gine_v_12_0_s43`, `sage_ae_v_12_0_s43`, `gine_v_12_0_s44`, `sage_ae_v_12_0_s44`
  4. as-of seeds: `gine_asof_v_12_2_s43`, `sage_ae_asof_v_12_2_s43`, `gine_asof_v_12_2_s44`, `sage_ae_asof_v_12_2_s44` (`_20261208`)
  5. placement (i) and (ii): `gine_v_14_0_s42`, `gine_v_14_1_s42`
- **Timing:** the v_12_2 networks took 15 h (GINE) and 16 h (SAGE+AE) of GPU time. 8 seed networks ≈ 5 days, plus the 2024 GINE (a) and placement ≈ 2 days: the queue ends around 2026-12-15/16, not 12-13/14. §10 cut order among what is left: as-of seeds → placement (ii) → tip seeds. Note: the plan's queue order is tip seeds → placement → as-of seeds; on 2026-12-08 the as-of seeds were put before placement (they give the e_8_5 headline its n = 3). The author chose (2026-12-08) to keep the as-of seeds before placement. If time runs short, placement (ii) is the job left unfinished, and that is recorded as a deviation from the §10 cut order.
- **Watchers:** in this shell `grep` is a wrapper function, so tab patterns never matched and the old shell watchers never fired. Use `command grep` or Python to read `runs/queue_status.tsv`. A few old status lines start with NUL bytes from the power cut; strip them when parsing.
- **CPU (agents):**
  - None. W3 and W5 CPU work is done.

## Next

- Training, scoring, the clean-seed harness run and the HF backup are done; the GPU queue is empty.
- Final reports written as new files: `reports/Results report (final).md`, `reports/Work report (final).md` (drafts kept). Updated 2026-12-12 with the clean tip seeds. Open: data release.
- Ask the author for the data-release decision (§11 gate), then write the Results report and the Work report (§9). The Work report must cover the overlapped runs, the SSD format and recovery (35,303 v2 graphs lost), and the OOM re-queue.
- Kaggle upload: undecided (author).
- Sudo cleanup (ask the author): stale `/dev/mapper/ssd_ntfs_ro` and its loop device.

## Blocked / waiting

- Data-release decision (author), due before the final reports.
- BitcoinHeist Tier 2 (re-implementation, 2–3 dev days plus a disk slot): not started. Design in `reports/w4/bitcoinheist_design.md`.

## Notes

- v_12_1 last.pt was RNG-complete for resuming: batch order comes from `training_sampler.set_epoch`.
- bitcoind is synced (978,931). RPC through bitcoin-cli is denied for user sempai; REST works.
- pandas and pyarrow are not installed (installing would be a download), so graph_meta is `.npz`.
- Root disk has about 8.6 GB free. RF pickles and large outputs go to `/mnt/mydrive/validation-model/paper_run/`.
