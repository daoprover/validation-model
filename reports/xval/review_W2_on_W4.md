# Cross-review: W2 (fresh-address track) on W4_findings.md (baselines and controls)

Reviewer: W2 auditor, round 2. Read-only. Evidence comes from the repository and from my W2 audit
(`reports/xval/W2_findings.md`). Each point gives: claim → finding → proposed resolution.

## 1. Disagreements with W4's claims or estimates

1. **"None of the W4 GNN runs can run from vm-frozen" (W4 §2.8 note): too broad.**
   - These are JSON-only and supported by the frozen code:
     - W4.5 (ii), typed nodes + `graph_features "v5"` (W4's own §2.6; `graph_cache.py:586-589`);
     - W4.6 GCN, GraphSAGE and GAT;
     - W4.1 (b) if the residual body is accepted.
   - Only (a), the `graph_gine_2024` variant of (b), (i) and (ii′) need new code.
   - Resolution: run every JSON-only W4 GNN from the frozen tag. Move to the dev commit only what needs new
     code. This keeps comparisons with v_12_0 on identical code.
2. **chain_span speed quoted as a pass speed.** "chain_span ran at 65–71 blocks/s" is the resumed tail
   (`chain_span_20261121_234644.log`, from block about 623k). The first segment ran at 228–361 blocks/s over the
   same ranges as chain_degree (`chain_span_20261121_111330.log`).
   - The low rate coincided with a v7 GNN training (memory note v7: GNNs with f4 input finished 2026-11-22 09:00).
   - Resolution: use "about 2 h alone, about 2× slower next to a GNN" for every REST pass, and never overlap a
     pass with a GNN.
3. **W4.3 Tier 2 cost of 5–15 h of disk slot.** The block read itself is about 2 h; the rest is main-process
   CPU for the per-day transaction graph (6–15 h).
   - If that CPU work runs inside the disk slot, it blocks the GPU queue for up to 15 h, while the disk is idle
     most of that time.
   - Resolution: have the pass only extract the compact per-day data it needs to `/mnt/mydrive` (disk-heavy,
     about 2–3 h). The daily-graph features then run as a separate disk-light CPU job, next to GNN training.

## 2. Conflicts with W2

4. **Merging the BitcoinHeist pass with the W2.3 exact as-of pass (W4 §2.4).**
   - What the two passes share is only `_fetch_block` (block + spenttxouts) over the same blocks.
   - What each computes is different:
     - W2.3: running per-address counters (tx, recv, last) over 156.8M counterparties, answered per graph at
       its exact height. Needs blocks 0–975,359, about 12–17 GB RAM, and about 0.5 dev day.
     - W4.3: per-day transaction graphs, starter transactions, and length/weight/count/looped for 351,501
       targets. Needs 2–3 dev days, untested definitions, and validation against the CSV.
   - W2.3 is on the critical path: its result decides the GINE retrain (decision 0.4), the table SAGE+AE as-of
     is trained on, and exact v4a/v5a. W4.3 Tier 2 is a Tier 2 baseline.
   - Merging would tie W2's critical path to W4's slowest script, to save about 2 h of disk.
   - A combined main process would also need both memory footprints at once: about 15 GB for W2.3 plus W4's
     per-day graphs.
   - Resolution:
     - Do **not** merge by default. Write the worker layer so both scripts can share it: a function returning
       per-block (address hash, role, tx position, amount) arrays.
     - Merge only if W4.3's script has passed its CSV validation by the time the W2.3 slot is due. Never delay
       W2.3 for it.
     - Otherwise run W4.3 as its own disk slot later in the Tier 2 window.
5. **Placement control W4.5: tip or as-of tables?**
   - Both arms compare with GINE v_12_0, which uses tip statistics:
     - (i) shuffles `node_chain_v1.npy`;
     - (ii) uses `graph_features "v5"`, which is tip (chain_degree_v2.npz).
   - That is internally consistent. The claim it tests ("placement matters") belongs to the retrospective result.
   - Resolution: state "all W4.5 arms use tip statistics, like v_12_0". Do not run an as-of placement control
     unless the fresh-address result becomes the abstract's claim about placement. If it does, an as-of arm (i)
     on `node_chain_asof_v2.npy` adds about 7–10 GPU h, Tier 3.
   - Note for (ii′): pooled summaries from the node table must use the same table as the comparison network.
6. **"2024 GINE vs final ensemble" (decision 0.5): which final ensemble?**
   - The 2024 GINE (a) uses no chain statistics, so it is a past-only model. The fair primary comparison is
     against the **fresh-address result**, with e_8_1 reported beside it.
   - W4.1 (b) on `typed_chain` uses tip node statistics. It belongs to the retrospective side; its tip/as-of
     status must be stated.
   - Resolution: pre-register "2024 GINE (a) vs fresh-address result (primary) and vs e_8_1 (secondary); (b)
     labelled as using tip node statistics." This is wording in 0.5 before the run.
7. **Simple baselines W4.2 on set v5.** Set v5 contains tip statistics (cd_*, cs_*). For the fresh-address
   comparison, the leakage-free counterpart is v4a (or the exact v4x/v5a after W2.3).
   - Resolution: add LR/RF on v4a, or on exact v5a if built, as a labelled row. CPU minutes; it reuses W4's
     estimator switch.
8. **Post-tag code: one shared dev commit.**
   - W2 and W4 touch the same modules:
     - `models/tabular/features.py`: W2 new CHAIN_TABLES keys; W4 Tier 1b daily features.
     - `models/tabular/train_tabular.py`: W4 estimator switch.
     - `dataset/node_chain.py`: W4 shuffle store.
     - `dataset/graph_cache.py`: W4 `thesis` mode.
     - `models/gnn/gat/model.py`: W4 `graph_gine_2024`.
     - `perturb_node_chain.py`: W2 patch.
   - Resolution: one reviewed dev commit (tag e.g. `paper-run-2026-12-dev`), with additive code paths only.
     Regression test: re-score v_12_0 GINE and one tree (v_10_0) with the dev commit and require identical
     `scores_test.npz` (max |Δ| < 1e-6, as `perturb_node_chain` "exact" did), plus the 115 existing tests.
     Record the commit per run.
9. **Queue order and GPU totals.**
   - W4 proposes (b) before (a). That fits W2: after the GINE as-of resume, (b) runs while the W2.3 script and
     (a)'s projection code are written. Then come the W2.3 disk slot, the re-scores, and (a).
   - Combined Tier 1+2 GPU (my reading):
     - W4: Tier 1 9–19, Tier 2 12–16;
     - W3.1 tip seeds: about 34;
     - W2 (resume, scoring, SAGE+AE as-of, conditional GINE retrain, as-of seeds): 33–60;
     - total about 88–129 GPU h, against the plan's ≈100 (20 + 80).
   - Disk slots: W1 graph_meta (index.pkl + record timestamps) about 1–2 h, W2.3 about 3 h, W4.3 Tier 1b
     0.5–1.5 h, W4.3 Tier 2 extraction about 2–3 h.
   - Resolution: §10 should list disk slots as separate queue items, and say that W4.3 Tier 2 and W4.6 are the
     first to cut if the total exceeds about 10 days.

## 3. Missed by W4

10. **Table 16 and the review band for the fresh-address result (W4.4, second half)** can only be produced after
    W2's selection. The selected ensemble's scores must exist under the W5 protocol (group-aware out-of-fold
    folds).
    - W4's e_8_1 numbers (332 false alarms, τ_r 0.1155) come from the old stratified folds.
    - Resolution: compute both tables with the same protocol. Mark the e_8_1 table "published protocol".
11. **W4.5 (i) shuffle seed.** W4 proposes seeding the shuffle by graph address. That is good.
    - Also: the shuffle must keep nodes without statistics in place. `perturb_node_chain.py` shuffles only rows
      with `logd > 0`; the as-of table floors counts at 1, so `logd ≥ log 2` there too.
    - The labelled address never has statistics (memory note v8), so it is unaffected.
    - Resolution: copy the `has` mask logic into `dataset/node_chain.py` and state it.
12. **W4.1 (a) node features "max time label".** Timestamps are in the cache records (`graph_cache.py:214`). W2.3
    needs the per-graph maximum of the same timestamps (exact last height).
    - Resolution: the W1 record pass that extracts last height can also emit any per-graph time aggregates W4
      needs, so the records are read once.

## 4. Points of agreement (no action)

- No BitcoinHeist code is stored locally. Downloading it needs the author's approval; a re-implementation must be
  validated against the 2,618 test + 2,859 validation CSV rows.
- W4.5 (ii) as GINE + graph-level set v5 (JSON only) as the pre-registered placement control, with the
  counterparty-set differences listed. This matches my reading of v5: per-role aggregates over v7_counterparties
  rows, not over the node table.
- The bitcoind datadir and the cache share the rotational sda, so passes are serial with GNN runs.
