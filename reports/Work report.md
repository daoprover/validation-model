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

## Step 1: cross-validation of the plan against the code (2026-12-05, 23:02–23:45)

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

## Still open after step 1
- Author gates listed in `paper_run/Run plan (executed).md` §11.
- W1 (graph_meta via the meta pass), the W5 harness, and the dev tag `paper-run-2026-12-w1` come next. No W2–W4 test score is computed before the gate answers.
