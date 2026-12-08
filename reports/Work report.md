# Work report: paper re-validation run

Run plan: `paper_run/Run plan.md` (v1) → `paper_run/Run plan (executed).md` (v1.1, changes C1–C40).
Each step below gives the question, what was run (run ids, commit, wall time), the outcome, and how it helps the paper. Steps are listed in execution order.

---

## Step 0: infrastructure (session 1, 2026-12-05, 22:47–23:10)

| Step | What was run | Outcome | How it helps the paper |
| --- | --- | --- | --- |
| Inputs | Paper, TODO and both reviews copied from `~/Projects/bitcoin-paper copy` into `paper_run/` | `reports/paper_snapshot.md`, SHA-256 `e24f885de06f…3b48` | Every entry of the number diff refers to one fixed text |
| Drive and node | The author mounted `/mnt/mydrive`, added the fstab entry (`nofail`), restarted bitcoind and enabled linger | bitcoind REST up (catching up from 977k; the dataset ends at 975,359) | Removes the cause of the Nov 24 – Dec 5 stall (the drive was not mounted after reboot) |
| Preflight | `scripts/preflight.sh` | PASSED: split_v4 263,219 / 44,482 / 43,800; GPU RTX 4070; env = `runs/env.lock.txt`; root disk only 9 GB free | Reproducibility appendix (environment lock) |
| Checksums | `scripts/checksums.sh` (unit paper-checksums, 55 s) → `runs/CHECKSUMS.txt` | Split manifests, prune.pkl, chain tables, v8 chunks, cache manifest (515k files), label files | Proves split_v4, labels and cache are unchanged through the run |
| Tests | `python -m unittest discover -s tests` | 115 / 115 OK | — |
| Commit and tag | 531a763 `paper-baseline-2026-12` (269 files); force-added the research scripts under the ignored `data/models` | Closes the CHECK "Commit the code since c59bbd8" | Code availability statement |
| Frozen worktree | `../vm-frozen` at the tag; imports checked to resolve to it | — | Every run records the code it ran |
| Decisions | `runs/DECISIONS.md` (§0, unchanged) committed in 80439c2 before any new test score | — | Pre-registration of headline rules (reviewer risk 2) |
| Queue | `scripts/queue_runner.py` as systemd user unit `paper-queue` (enabled, survives reboot) | Serial GPU / disk-slot queue, RUNLOG, QUEUE.md | Nothing is lost on a reboot |
| Checkpoint check | run `chk_v_12_1_ckpt_20261205` (vm-frozen@531a763, 6 min) | PASSED: `last.pt` has every state key (23 epochs); `best.pt` re-scored validation AP 0.82831 = stored 0.82831 | The resume continues the same run (W2.1) |
| GINE as-of resume | run `gine_v_12_1_s42_20261205` (vm-frozen@531a763), started 23:07 | Running from epoch index 23 | Tier 1 fresh-address network (TODO item 1) |

## Step 1: cross-validation of the plan against the code (2026-12-05, 23:02–23:20)

**Method.**
- **Round 1:** five read-only auditors, one per workstream. Each read the plan, the paper, the reviews and the code, and inspected the configs, stored outputs and data layout. No GPU, and no walks of the HDD while the GNN trained.
- **Round 2:** each auditor reviewed another's findings: W1↔W5, W2↔W3, W4→W2 and W2→W4.
- **Files:** `reports/xval/W*_findings.md` (1,295 lines) and `reports/xval/review_*.md` (623 lines).

**Verdicts.**

| Workstream | Verdict | Main change |
| --- | --- | --- |
| W1 | Feasible, mostly cheap | graph_meta from two single-file reads plus one short disk slot; most CHECK items answered already |
| W2 | Needs changes | e_6_1b redundant; three tip mirrors unmatched; the mean-replace check cannot show validity, so the exact pass matters |
| W3 | Feasible with changes | Seeds need JSON only; no bootstrap code; components may be degenerate; packing dropped |
| W4 | Needs changes | 2024 code found in git; LR/RF and the address projection need new code; BitcoinHeist needs a new block pass |
| W5 | Gate passes from stored files | Gate must use the original folds; missing metric code listed; tree jobs touch cache_v4 |

**Gate result (already established, to be reproduced by the harness).**
- e_8_1: AP 0.86171, ROC AUC 0.95548, 3,859 flagged anomalies, 332 false alarms (τ 0.651134).
- e_6_1: AP 0.83564. e_7_0: AP 0.84761. GINE v_12_0: AP 0.84724.
- All four reproduce from stored ensemble scores and from a stacker refit on member scores, so stop rule 0.6 is not triggered.

**Conflicts between auditors and how they were resolved.**

| Conflict | Resolution | Why |
| --- | --- | --- |
| Re-split cost: W3 said 15–27 disk-slot h for 3 splits; W1 said about 3 h per split | W1's estimate adopted (about 6 disk-slot h for 3); re-splits use a new hard-linked cache root, never cache_v4 (W3's point) | Measured: the split_v4 build pruned about 68.6k graphs in about 78 min (`build_cache.log:945`); pruning stops reading at the edge section |
| Cluster unit: W3 wanted split groups primary; W2 wanted components primary | Components primary unless the largest holds ≥ 20% of the split; otherwise recomputed groups primary and components reported as "dominated by one cluster" (author gate) | Groups ignore test–test transaction links (W2); components may be one giant cluster (W3); the measured share decides |
| Merge the BitcoinHeist pass with the exact as-of pass (W4 proposal) | Not merged; only the block-iterator module is shared | Merging delays the W2 critical path by 2+ days and risks running out of RAM, to save about 2–3 h of disk (W2, W4 review) |
| 2024 GINE (a) early in the queue (W2) | (b) takes that slot; (a) after the ladder selection | (a) needs 0.5–1 day of new code and a dry run (W4) |
| Conti handling (W5: drop Conti-table addresses from test) | Conti removed from LOSO and from the licence gate; optional exclusion of its 15 `ransomwhereConti` test graphs only | All 75 Conti addresses are Ransomwhere labels; dropping the table's 741 addresses would drop Real-CATS and Ransomwhere graphs (W1) |
| e_8_x ids for the new mirrors (W2) | e_9_3 / e_9_4 / e_9_5; seed ensembles `<base>_s43` | `e_8_1*` globs would catch e_8_10/e_8_11 (W3) |
| As-of seeds cut before tip seeds (v1 cut order) | Proposed equal rank (author gate) | The abstract leads with the fresh-address result, which needs the seed mean of decision 0.2 (W3) |
| Decision 0.3 / 0.4 wording | Clarifications C28–C29 proposed; DECISIONS.md not edited | Seed variation of OOF AP is 0.0019–0.0026; single-network seed SD about 0.005 (W3) |

**How this helps the paper.**
- **Facts found before any training:**
  - the dataset total is 55,077 anomalies (15.7%), not 51,077 (14.5%);
  - the loss formula and the BatchNorm claim in §6.2 are wrong;
  - the 0.37 stacker weight is the plain set-v5 tree;
  - Conti is not a label source;
  - "matching graph-size distributions" between train and test is false;
  - validation prefers e_8_0 over e_8_1;
  - three numbers have no source found (Table 14 era-balanced row, ^x14 figures, the 2020–2022 false-alarm rates).

  All of these go into the paper edit list.
- **e_6_1b removed:** one Tier 1 item fewer. The ladder now compares like with like, which strengthens the fresh-address claim against reviewer risk 3.
- **Exact pass:** ranked as the real validity check. Without it the paper must say "approximately as-of".
- **Budget:** about 13–24 GPU h for Tier 1 and 90–110 for Tier 2, plus about 7–10 h of disk slots, instead of v1's 20 / 80 with packing.

## Step 2: author gate, harness and dev code (2026-12-05 23:20 – 2026-12-06 00:30)

| Step | What was run | Outcome | How it helps the paper |
| --- | --- | --- | --- |
| Author gate §11 | Author: "Accept all defaults" | Clarifications appended to `runs/DECISIONS.md` (equivalence, materiality, 2024 comparison, placement control, seed means, Louvain cluster unit, legacy gate protocol, cut order). Real-CATS kept, Conti row dropped, no downloads, literal 2024 GINE | Pre-registration completed before any new test score (reviewer risk 2) |
| Cluster unit | `vm-dev evaluation/graph_meta.py --components-only` (W1) | Largest within-split component: 16.1% of test (effective number 38.5), 20.8% of validation (23.1). Louvain per split: about 32k groups, largest 0.23%, effective number about 5k | The component bootstrap would rest on about 30 effective clusters; Louvain gives honest cluster intervals (rule 1.10) |
| W5 harness | `evaluation/revalidate.py`, `metrics.py`, `bootstrap.py`, `rescore_identity.py` (tag paper-run-2026-12-w1); 10 tests | Gate PASS, exact to 1e-6: e_8_1 0.8617106 / 0.9554762 / 3,859 / 332; e_6_1 0.8356400; e_7_0 0.8476125; GINE v_12_0 0.8472430 (`reports/gate.csv`). Cross-checked with sklearn on stored scores. Paper interval e_8_1 − e_7_0 +0.0141 [0.0121, 0.0161] reproduced | Stop rule 0.6 not triggered; every later number comes from one tested implementation |
| W1 facts | `reports/w1_facts.json` (36), `runs/RUN_INDEX.csv` (128), `reports/appendix_draft.md` | Answers with evidence for the CHECK items: parameter counts 182,789 / 221,222; LayerNorm; loss ÷ Σw; e_8_1 weights; cap rule; hub AP; 55,077 anomalies; Ransomwhere 11,178; 178,325 unique anomaly addresses; Conti adds nothing | Closes most of the reproducibility-appendix CHECKs |
| Meta-pass code | `evaluation/graph_meta.py` (tag paper-run-2026-12-w1b) | Read-only on cache_v4; float64 export; train Louvain (197 s, 5.4 GB) | Years, groups, sources, white kinds and exposure for every metric; tree jobs never touch the cache again (C17) |
| Dev batch 2 | Tag paper-run-2026-12-w2 (b50dd69), 176 tests | W2: node-table transforms, exact as-of pass, configs for e_6_1x … e_8_6, e_9_3/4/5 and approximate fallbacks. W4: thesis projection, `graph_gine_2024`, LR/RF and export reader, Table 16 script. W3: seed configs, seed averaging, group-subsampled trees | Everything for Tiers 1–2 is code-complete before the GPU frees up |
| Table 16 for e_8_1 | `data/models/audit/white_kind_breakdown.py` (W4, CPU) | Random whites 320 / 28,559 false alarms; exchange customers 12 / 7,737; every other kind 0; review band 4,191 / 6,290 / 33,319. The same script reproduces the paper's e_4_0 table exactly | Replaces Table 16 (TODO "Optional: Table 16 for e_8_1") |
| Queue | `scripts/queue_batch2.py`: 13 jobs after the meta pass | Dev-code jobs are guarded on the C38 identity check (`runs/checks/identity_w2.ok`); frozen-code seed jobs are checked by config SHA-256 | Provenance: every run is tied to a tag and a checked code path |

## Step 3: generalisation, leave-one-source-out, evasion, inference time (W5, 2026-12-06, CPU)

| Step | What was run | Outcome | How it helps the paper |
| --- | --- | --- | --- |
| Forward in time | 33 tree jobs (`tab_fit_*`, `tab_loso_*`; vm-dev d109a13 scripts, configs `models/tabular/paper_gen/`); resumed after the outage in unit `w5-generalisation-20261206-r2` | Arm B (pre-cut training) loses 0.24–0.31 AP on late test at every cut (v3, 2020 cut: 0.452 vs 0.696); arm C (size-matched random) 0.684, so the loss is time. Unseen families (mostly Deadbolt) drop to 0.156 | §10 limitation: the random-in-time split hides a large temporal effect (reviewer temporal-leakage concern) |
| Leave-one-source-out | Same batch | Held-out source AP falls 0.22–0.46 (Real-CATS precedence, v4a_exact 0.284 vs 0.592; recall 0.004–0.011) | §10 limitation: source shift; WatchYourBack is labelled "source + family shift" |
| Exclusion-only rows | Stored predictions | e_8_1 0.929 without Real-CATS anomalies; 0.861 without the 15 ransomwhereConti graphs | Shows the headline is not carried by Conti; Real-CATS is the hardest source |
| Evasion | `report/evasion.py` | Moving counterparty-degree features to white medians: v4a_exact 0.835 → 0.773, v5 0.842 → 0.790 (all chain columns 0.757), below v3 without chain features (0.812) | Robustness paragraph |
| Inference time | `report/inference_time.py` | Tree ≈ 29 ms per address on CPU (record read 19 ms); GNN ≈ 1.9 ms per graph batched on GPU; graph building and counterparty lookups not measured | Deployment paragraph, with the unmeasured parts stated |
| Check | Recomputed arm A v1 at the 2020 cut from stored scores | 0.6142200 = report | — |

## Step 4: tree seeds and group-subsampled trees (W3, 2026-12-06, CPU)

| Step | What was run | Outcome | How it helps the paper |
| --- | --- | --- | --- |
| Exact-tree seeds and export twins | 16 jobs, `runs/cpu_jobs/w3_exact_tree_seeds_20261206.tsv` (vm-run-w2@b50dd69) | Test AP over seeds 42/43/44: v4a_exact 0.8336 ± 0.0009, v5a_exact 0.8373 ± 0.0011, v4a export 0.8296 ± 0.0009. Seed-42 export twins are bit-identical to the stored v_10_2/v_10_3. Seed 42 has the highest validation AP in 5 of 6 rows | n = 3 means for the tree rows (decision 0.2); confirms the export path changes nothing |
| Group-subsampled trees (Tier 2 substitute for re-splits, C23) | `tab_subsample_{v1,v3_r2,v4a_exact,v5}_s42` (5 draws of 80% of 158,317 train Louvain groups); resumed after the outage | Test AP v1 0.757 ± 0.004, v3 0.808 ± 0.002, v4a_exact 0.828 ± 0.001, v5 0.838 ± 0.002. The ranking v1 < v3 < v4a_exact < v5 holds in every draw; gaps are stable (v5 − v4a_exact +0.009 to +0.012) | Shows the feature-set ranking is not an artefact of one training set; the spread from training data is 2–7 times the tree-seed spread |
| Check | Recomputed v_17_2 seeds and the v5 subsample from stored scores | Exact match | — |
| RUNLOG repair | 1,755 NUL bytes from the power cut stripped; damaged copy kept | No rows lost (cross-checked against both status files) | Run log stays complete |

## Paper edits made on the author's request (2026-12-06)

The author asked for the meaning of seeds and the use of each data part to be added to the paper. Edited in `paper_run/Paper.md`; `reports/paper_snapshot.md`, the basis of the number diff, is unchanged.

| Where | Change | Source |
| --- | --- | --- |
| §5 ^d1 | 300,424 white / 51,077 anomaly (14.5%) → 296,424 / 55,077 (15.7%) | split_report.json; `runs/graph_meta.npz` (W1 fact 9a) |
| Table 4 | Mock train/validation counts replaced: 42,031 (16.0%) and 6,684 (15.0%); total 55,077 (15.7%); new column "Used for" | Same |
| §7 new ^e1a | Data used at each stage: train fits parameters (trees hold out 10% for early stopping); validation makes every choice (epoch, tree setting, stacker weights, thresholds by F0.5 on 5-fold OOF); test scored once | `train_gat.py` (the external validation directory overrides validation_split), `train_tabular.py:107`, `evaluation/ensemble.py:172-180` |
| §7 new ^e1b | What a seed is and what it changes (weights, dropout, batch order; tree early-stopping holdout and feature subsets); data, cap and stacker folds fixed at 42 | `train_gat.py:109,125,210`; seed configs differ from seed 42 only in `training.seed` |
| §7 ^e4 | Last sentence shortened to point to ^e1b | — |

## Step 5: as-of networks, ladder and the fresh-address choice (2026-12-07 to 2026-12-08)

| Step | What was run | Outcome | How it helps the paper |
| --- | --- | --- | --- |
| GINE as-of on the exact table | `gine_v_12_2_s42_20261206` (vm-run-w2@b50dd69); about 15 h of GPU, interrupted by a shutdown (18:31–22:42) and resumed from its checkpoint | Best epoch 32: validation AP 0.8406, test 0.8385 (tip GINE 0.8472) | Fills Table 13's pending GINE row; decision 0.4 carried out |
| SAGE+AE as-of on the exact table | `sage_ae_v_12_2_s42_20261206`, 16 h | Best epoch 38: validation 0.8401, test 0.8435 (tip 0.8477) | Second as-of network for the ladder |
| Ladder configs | `make_configs.py --gine-asof v12_2_exact --force` (only the 4 ensembles with the GINE as-of member changed; none had been evaluated); tag w3 | — | Provenance (C38) |
| Ladder evaluation | `harness_ladder_group_oof_20261208` (47 min): 13 ensembles, 4 networks, 17 pre-registered pairs | Every as-of row is 0.003–0.007 below its tip mirror; published e_8_1 / e_7_0 / e_6_1 / e_6_0 reproduce exactly | Pre-registered comparison 0.5; stop rule 0.6 checked again |
| Fresh-address choice | `report/select_fresh.py` (committed before the output) → `reports/decision_0_1.json` | e_8_6 best on validation (0.8562); e_8_4 and e_8_5 equivalent; **e_8_5 chosen** (fewest members). Test: 0.8545 [0.8386, 0.8691] vs e_8_1 0.8617 | The abstract's lead number (decision 0.1), chosen without test data (reviewer risk 2) |
| As-of seeds queued | Seed configs (tag w3b, worktree vm-run-w3b); 4 GPU jobs after the tip seeds | — | Decision 0.2: n = 3 headline means |
| Draft Results report | `reports/Results report.md` | Provisional seed-42 numbers; claims to change; contingencies | Lets the author start on §8.6, §10 and the abstract |

**Deviation:** none. The ladder spec added descriptive pairs (each candidate vs e_8_1) besides the pre-registered ones; they do not enter the choice.

## Still open after step 1
- Author gates listed in `paper_run/Run plan (executed).md` §11.
- See `runs/STATE.md` for the queue and the next steps.
