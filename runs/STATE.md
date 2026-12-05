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

## Running / queued

See `runs/QUEUE.md`. At the end of session 1: checkpoint check of v_12_1, then the GINE as-of resume.

## Blocked / waiting

- Cross-validation of the plan by five sub-agents (prompt step 2) — next step; W2–W4 training waits for it.

## Notes

- v_12_1 last.pt: epoch index 22 (23 epochs done), optimizer/scheduler/early-stopping/best/RNG(torch, cuda)
  present; no numpy/python RNG, but batch order comes from `training_sampler.set_epoch(epoch)`.
- bitcoind RPC via bitcoin-cli gives "Permission denied" for user sempai (cookie in the bitcoin group);
  REST works and is what the pipeline uses.
