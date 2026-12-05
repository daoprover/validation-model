# Run state — paper re-validation

Updated: 2026-12-05 (session 1, orchestrator). Plan: `paper_run/Run plan.md` (executed version:
`paper_run/Run plan (executed).md` once written). Decisions: `runs/DECISIONS.md`. Live queue: `runs/QUEUE.md`.

## How to continue (any new session)

1. `findmnt /mnt/mydrive` (fstab entry with `nofail` exists since 2026-12-05) and
   `systemctl --user status paper-queue` (enabled, linger on; it starts again after a reboot).
2. Read this file, `runs/QUEUE.md`, the tail of `runs/RUNLOG.csv` and `runs/queue_runner.log`.
3. Add GPU / disk-heavy jobs only by appending a line to `runs/gpu_queue.txt` (8 tab-separated fields,
   see `scripts/queue_runner.py`). Pause: `touch runs/queue.pause`. Skip a job: `touch runs/queue.skip.<run_id>`.
4. Training code runs from the frozen worktree `/home/sempai/Projects/vm-frozen` (tag
   `paper-baseline-2026-12`, commit 531a763) with working directory = the main repo (relative `./data`
   paths resolve to the shared data). New scripts are committed in the main repo before a run uses them.

## Done

- Preflight (`scripts/preflight.sh`): PASSED 2026-12-05 22:5x. Drive mounted, fstab fixed (by the author),
  bitcoind REST up (was still syncing past 977k; dataset end block 975,359), split_v4 sizes 263,219 / 44,482 /
  43,800, GPU RTX 4070 12 GB, env matches `runs/env.lock.txt`, linger on. Root disk has only 9 GB free:
  new large outputs go to /mnt/mydrive.
- Checksums `runs/CHECKSUMS.txt` (split folder manifests, prune.pkl, chain tables, v8 node-chain chunks,
  graph-cache manifest, label files). Full content hash of the 515k cache files: not done (disk slot, later).
- Baseline commit 531a763 + tag `paper-baseline-2026-12`; frozen worktree created.
- Paper snapshot `reports/paper_snapshot.md` (SHA-256 e24f885d…3b48), from `~/Projects/bitcoin-paper copy`.
- `runs/DECISIONS.md` committed.

- Checkpoint check `chk_v_12_1_ckpt_20261205`: PASSED (val AP 0.82831 reproduced; runs/checks/v_12_1_checkpoint.json).
- Cross-validation of the plan (5 audits + 6 cross-reviews, reports/xval/): done 23:20. Executed plan:
  `paper_run/Run plan (executed).md` (C1-C40). Outcome in `reports/Work report.md` step 1.
  Acceptance gate already reproduces from stored files (e_8_1 0.86171/0.95548/3,859/332; e_6_1 0.83564;
  e_7_0 0.84761; GINE v_12_0 0.84724) - the harness must reproduce it itself before any new score.

## Running / queued

- `gine_v_12_1_s42_20261205` (W2.1, GINE as-of resume from epoch index 23), started 23:07; ~1.8-2 steps/s
  while the cache is cold (4,116 steps/epoch); early stop at epoch 31 at the earliest. Live: runs/QUEUE.md.

## Blocked / waiting

- AUTHOR GATES (executed plan §11): confirm §0 + clarifications C28-C33, cluster unit C16, cut order C35;
  Real-CATS keep/drop (before Tier 2); downloads (BitcoinHeist code, Elliptic++); 2024 thesis feature
  definitions + pair cap (C7); SSD sdb1 use. Defaults in the executed plan; no W2-W4 TEST score before the answer.

## Next (no gate needed)

1. Dev worktree `../vm-dev` → harness (`evaluation/revalidate.py`, bootstrap, group folds), node-table transforms,
   meta-pass script; commit + tag `paper-run-2026-12-w1` after tests + re-score identity check (C38).
2. Queue the meta pass (disk slot) after the resume; then v_12_1 scoring + reliance check (GPU).
3. CPU now: W1 facts → reports/w1_facts.json, RUN_INDEX.csv (keys = run dirs), Table 16 for e_8_1.

## Notes

- v_12_1 last.pt: epoch index 22 (23 epochs done), optimizer/scheduler/early-stopping/best/RNG(torch, cuda)
  present; no numpy/python RNG, but batch order comes from `training_sampler.set_epoch(epoch)`.
- bitcoind RPC via bitcoin-cli gives "Permission denied" for user sempai (cookie in the bitcoin group);
  REST works and is what the pipeline uses.
