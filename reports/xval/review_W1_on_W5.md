# Cross-review: W1 auditor on W5_findings.md (+ W3 §W3.3 re-split estimate)

Read-only; no GPU; no reads under split folders, cache_v4 records or scan dirs. Evidence = file:line or command output.

## 1. Where W5 and W1 agree (no action beyond merging)
- Gate on the legacy protocol: StratifiedKFold(5, shuffle, rs=42), C=1 on all validation, logits clipped at 1e-6
  (evaluation/ensemble.py:85-87, 165-173). Group-OOF τ/τ_r are new rows, not gated. Same as W1 §2.
- e_6_1 is two-for-two (v_10_2 + v_10_3), so e_6_1b is dropped. Table 4 = 42,031 / 6,684 / 6,362, total 55,077 (15.7%).
  Stored validCV prefers e_8_0 (0.86644) over e_8_1 (0.86511). No bootstrap code in the repo. Group ids are not stored.
- **W5 §2.14 is right and W1 missed it:** single-model rows must use raw scores. Example: GINE v_12_0 AP 0.84724 raw,
  0.84712 after the clip inside result.json. The clip belongs only inside the stacker.

## 2. Disagreements and corrections to W5
1. **§2.11, tree jobs "disk-heavy": right, and the cost is larger than W5 says.** W5 lists the feature pickles and one stat per
   GEXF. Every `train_tabular`/`run_ensemble`/`split_years` call also does the following:
   (a) `GraphCache.__init__` loads the 378 MB `index.pkl` and rewrites `config.json` inside cache_v4
   (dataset/graph_cache.py:439-452). The content is the same, but it is a write into the checksummed directory.
   (b) `ensure` calls `exists()` on each of the 351k `.pt` records, on top of the GEXF stats and the listdir of 3 folders
   (graph_cache.py:463-470, 560-576).
   On a cold HDD next to a GNN this is ~1.5 GB plus ~700k metadata seeks. I agree with W5's fix: export the feature
   matrices once in a disk slot. **I extend it:** the export must also include the raw labels and the year_first/med/last
   columns of all three splits. The graph_meta build (W1) can then be the same disk-slot job, because it reads the same
   index.pkl and tabular_v1.pkl. One read serves both.
2. **§2.9 Conti handling:**
   - W1's finding stands: Conti contributes **zero** labels. All 75 Conti ransom-payment addresses are already in
     Ransomwhere (family Conti) and were skipped as already_labeled (index/external_labels.py:314-325). No raw label has
     the `conti` prefix.
   - W5's "exclusion-only: remove the Conti-table addresses from test" mixes two things. Of the 741 addresses in the
     Conti CSVs, 666 are leak addresses (salary, reimbursement, victim). These carry other sources' labels
     (W5: ransomwhereUnlabeled, realcatsRansomware), so removing them would remove *Real-CATS/Ransomwhere* graphs,
     not Conti labels.
   - Replacement: "Conti is not a label source. The family Conti = 15 test / 72 train `ransomwhereConti` graphs from
     Ransomwhere (CC BY 4.0). No Conti LOSO or exclusion row is needed. If the author wants one, exclude the
     ransomwhereConti graphs only." Delete Conti from the §11 gate.
3. **§2.9 co-labelled membership: W5 is right, W1's §6.7 was incomplete.** extra_labels_v2/v3 keep one label per
   address. The skipped duplicates (v3 `duplicate 9,945`, `already_labeled 14,077`) are only in the raw source dirs.
   W1 will join the raw tables: realcats/CB.tsv, watchyourback_2026-11-15/, graphsense_*/, ransomwhere.json,
   BitcoinHeistData.csv, conti/*.csv and the white lists. All are on the root disk, so this costs only CPU minutes.
4. **§2.2 "verify the re-derived partition reproduces 263,219/44,482/43,800 and 4,801":** this needs the transaction sets
   of the 4,801 excluded graphs. cache_v4 never cached them (they are not in train/valid/test). The old
   v2/cache index (Nov 13) predates the v4 top-up. So it costs a read of the `<nodes>` part of 4,801 excluded GEXF files.
   It also assumes networkx Louvain gives the same result for the same seed, file order and version (now 3.6.1; the
   version on Nov 15 was not verified). W1 position:
   - The **folds and the cluster bootstrap need components within valid and within test only**: minutes, one index read.
   - The exact assignment groups are optional, with the reproduction check as W5 describes.
   - Louvain for the sensitivity analysis = the same `_louvain_groups` code run on test only.
5. **§2.6 years:** agreed. graph_meta will store `year_med`, `year = floor(year_med)` and `era_bin`
   (time_match.py:15; bins ≤2012 … 2022, 2023–2026). It will **not** store a per-graph era weight, because the weights
   depend on the evaluated subset (time_match.py:18-35).
6. **§6 "71% unchanged not found":** it is recomputable. On two 2M-row slices of node_chain_v1 vs node_chain_asof_v1,
   ~69% of rows are unchanged, logd changes in 31%, loglife in 30%, lograte in 1.7–3%, recv_share in 0%. The exact full
   figure takes one pass over the 2 × 2.5 GB tables. Bundle it with W5's era-probe pass (same files, one disk slot).
7. **§6 "1.5 hops not traced":** it is traced (index/pilot.py:1-25).
   - hop15 = the same graphs plus whole-chain context per counterparty: tx count, lifetime, hub flag, known flag.
     AP 0.686 vs hop1 0.701. It is not a larger graph.
   - hop2 = hop15 plus ≤ 10 transactions of each of the top 30 non-hub counterparties. AP 0.707.
   - Class (d), from data/models/pilot/sage_autoencoder/pilot_hop*/test.jsonl.

## 3. Conflicts with W1 deliverables (resolved proposals)
- **graph_meta schema:** W5 needs validation years, components within validation and within test, test Louvain,
  white_kind, source membership and target_exposed. W1 builds all of them. Add `split_component_id` (computed within each
  split) beside the global `component_id`; folds and bootstrap use the within-split id. Add `raw_label`.
  target_exposed and validation no_overlap come from one v7_counterparties pass (disk slot).
- **RUN_INDEX keys:** the alias key is the run-directory path (e.g. `v8/gine/v_12_0`), not the bare id. Bare ids collide:
  v_12_0 is both GINE and SAGE+AE; v_8_0 is GINE, SAGE+AE and a tree model. W5's harness must look up npz files by path.
- **Prediction format:** W5's names/labels/scores npz format is fine. New runs should also save raw logits, so later
  ensembles need no clip.
- **Missed by W5:** the e_8_3 mirror (e_8_2) has a different member structure, so exact tip mirrors are needed (W1 §2).
  The paper's loss divides by Σw, not B. GNN validation AP is in-sample for epoch selection; group-OOF does not remove
  that, so say so next to §8.3. The D5 white/anomaly conflict rule keeps the existing white (W1 §6.5).

## 4. Re-split cost: W3 (15–27 disk-slot h for 3) vs W1 (~3 h per split)
- W3's mechanism is correct but its volume is not. Pruning calls `transaction_node_keys(path)` (graph_cache.py:420-431).
  That reads the GEXF **only up to `<edges`** (graph_cache.py:338-348), not the whole file, and starts from the
  cached base record (no full parse). W3 assumed a full re-read of 0.5–0.9 TB.
- **Measured on the real split_v4 build:** 40,000/68,613 pruned records in 2,555 s (data/models/v4/build_cache.log:945).
  The remaining 28,613 took 2,165 s (build_cache_r2.log:13-39). That is ≈ 78 min for ≈ 68.6k pruned graphs, right after a
  218.9 GB cold cache build. So pruning ≈ 1.3 h per split, not 3–5 h.
- The address audit (W3: "+7 h of GEXF") is not needed. The noaddr audit checks shared tx, duplicate targets and identical
  features (evaluation/audit.py), and target exposure comes from the v7_counterparties hashes.
- **Verdict:** W1 is right within a factor of ~1.5. Per split: Louvain + assignment 0.5–1 h CPU; hard links ~10 min;
  pruning ~1.3 h disk; v1/v3 feature rows 0.3–0.7 h disk; audit and trees < 0.5 h. That is ≈ 3–3.5 h wall
  (≈ 2 h disk slot), or ≈ 6 disk-slot h for 3 splits, not 15–27. Sets v4/v5 stay out: they need new counterparty rows,
  221 min of GEXF per split (v7/extract_counterparties.log).
- **W3 is right that it must not write into cache_v4.** `ensure` writes pruned `.pt` files and rewrites index.pkl, and
  feature_table writes tabular_v*.pkl, all in cache.dir. This can be avoided without new model code:
  - Give the re-split hyperparams a new `cache_dir` (e.g. `/mnt/mydrive/validation-model/cache_resplit`).
  - Seed it once with a ~20-line script: hard-link the 351,501 base `.pt` files from cache_v4 into
    `cache_resplit/v1_fanout100_seed42/`, write an index.pkl holding only their base metas, and copy tabular_v1/v3.pkl.
  - Hard links leave cache_v4's names, sizes and content unchanged, so the CHECKSUMS manifest still holds.
  - Base keys (stem, size, mtime) are identical because the split folders are hard links too.
  - Then `ensure` only builds the new pruned records, in the new root (~73k files, a few GB of the 685 GB free).
- W3's group-subsampled training (CPU, zero disk) is a good cheap Tier-2 complement. True re-splits remain Tier 3, at
  ≈ 10 h wall for 3 splits.
