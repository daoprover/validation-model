# Run state — paper re-validation

Updated: 2026-12-06 ~00:30 (session 1, orchestrator). Plan: `paper_run/Run plan (executed).md` (v1.1, C1–C40).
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

## Running / queued (serial queue, in this order)

1. `gine_v_12_1_s42_20261205`: GINE as-of resume. Running at about 1.8 steps/s, about 38 min per epoch. Early stop at epoch 31 at the earliest, 37 at the latest.
2. `meta_w1b_20261205` (disk, about 1.1–1.8 h): `runs/graph_meta.npz`, float64 feature export to `/mnt/mydrive/validation-model/paper_run/features/`, heights, Louvain for all splits. (`meta_w1_20261205` is skipped.)
3. `ident_gine_v_12_0_w2_20261206` (GPU): C38 identity check. It writes `runs/checks/identity_w2.ok`, and every later dev-code job is guarded on that file.
4. `score_gine_v_12_1_w2_20261206`: v_12_1 approximate-table scores and the W2.2 reliance check.
5. `gine2024_v_13_1_s42_20261206`: 2024 GINE (b).
6. `exact_asof_pass_20261206` (disk, about 2.5–3 h, MemoryMax 20G): exact as-of pass, then `export-features`.
7. `score_exact_w2_20261206`: v_12_1, GINE v_12_0 and SAGE+AE v_12_0 scored on the exact table. This feeds decision 0.4.
8. `sage_ae_v_12_2_s42_20261206`: SAGE+AE as-of on the exact table.
9. `gine2024_v_13_0_s42_20261206`: 2024 GINE (a).
10. Tip seeds, frozen code: `gine_v_12_0_s43`, `sage_ae_v_12_0_s43`, `gine_v_12_0_s44`, `sage_ae_v_12_0_s44`.
11. Placement controls: `gine_v_14_0_s42` (i, dev code) and `gine_v_14_1_s42` (ii, frozen code).

## Next (orchestrator)

- **After meta_w1b:**
  - harness evaluate with graph_meta (Louvain cluster bootstrap, validation years);
  - tree identity check from the export: train v_10_0's config with `features_dir` into a scratch directory and compare with the stored scores;
  - CPU jobs from the export: W4.2 LR/RF (`models/tabular/hyperparams_w4_*.json`), Table 16 with year and batch rows, group-subsampled trees, era probe, generalisation trees;
  - number diff.
- **After score_exact:**
  - decision 0.4: validation AP of `data/models/paper/gine_asof/v_12_1_exact` vs `v_12_1_approx`. If material (> 0.003), queue the GINE v_12_2 retrain (`hyperparams_paper_v12_2_exact.json`), run `make_configs.py --gine-asof v12_2_exact`, and re-tag.
  - Exact trees v_17_0–3 (CPU, from the export).
  - Then the ladder (e_6_1x, e_8_3x … e_8_6, mirrors e_9_x) and selection on group out-of-fold validation (decision 0.1).
- **After selection:** seed configs for the as-of networks and v4a/v5a trees (`scripts/make_seed_configs.py`); queue the as-of seeds.
- **If the exact pass fails or is cut:** use `make_configs.py --asof-table approx` and label results "approximately as-of".

## Blocked / waiting

- Data-release decision (author), due before the final reports.
- BitcoinHeist Tier 2 (re-implementation, 2–3 dev days plus a disk slot): not started. Design in `reports/w4/bitcoinheist_design.md`.

## Notes

- v_12_1 last.pt was RNG-complete for resuming: batch order comes from `training_sampler.set_epoch`.
- bitcoind is synced (978,931). RPC through bitcoin-cli is denied for user sempai; REST works.
- pandas and pyarrow are not installed (installing would be a download), so graph_meta is `.npz`.
- Root disk has about 8.6 GB free. RF pickles and large outputs go to `/mnt/mydrive/validation-model/paper_run/`.
