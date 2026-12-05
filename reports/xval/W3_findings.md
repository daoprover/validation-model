# W3 findings: seeds and statistics (plan §6, rule 1.10, decision 0.2)

Auditor: W3 sub-agent, 2026-12-05. Read-only audit against HEAD 80439c2 / frozen tag 531a763
(`git diff --stat 531a763 HEAD -- models dataset evaluation cli.py` is empty, so the frozen training code
is the same code). No GPU used. No file read under cache_v4, v8_node_chain or the split folders.

## 1. Summary

- **W3.1 tip seeds: feasible as planned, OK with small changes.** Seed configs follow an existing pattern:
  only `meta.version`, `training.seed` and `testing.model_path` change. `dataset.seed` must stay at 42,
  because it names the graph cache and fixes the fanout sample that the node-chain table replays. All 21
  aligned `_s43`/`_s44` tree members of e_8_1 already exist with stored validation and test scores. e_8_7/e_8_8
  need only two new ensemble JSONs. The seed-averaged row needs a small script; no code supports it today.
  GPU cost: about 34 h for both seeds (GINE 9.1 h + SAGE+AE 7.6 h per seed), range 30–40 h.
- **§2.5 multi-model packing: not recommended for W3.1.** It would mean rewriting the single-model training
  loop (`train_gat.py:107-430`). Packed runs would come from non-frozen code. The dropout and initialisation
  random streams would differ from a standalone run. The gain is about 30–35%, not 2–4×: the two networks
  stop at different epochs and both already train at about 8 steps/s, so data loading is the limit.
- **Rule 1.10 cluster bootstrap: the ids do not exist, and the primary cluster unit is probably degenerate.**
  split_v4 stores no component, Louvain or group id. No bootstrap code exists in the repository at all: the
  paper's interval 0.012–0.016 came from a scratchpad script that is now lost. Component ids for test and
  validation are cheap to compute from the graph-cache `index.pkl` (378 MB). Evidence points to large test
  components (pruning hit 28% of train graphs; one 31,834-graph component before the Louvain cut). I propose
  the split's **assignment group** (refined Louvain group, ≤ 100 graphs) as the primary cluster and the
  components as the sensitivity check. This swaps the plan's order unless the measured component sizes turn
  out to be harmless.
- **W3.3 repeated splits: over the 1-day threshold.** Every re-split re-reads the GEXF files of about 73k train
  graphs to prune them, and it writes into the frozen cache_v4. I propose cutting it to Tier 3 or deferring it,
  and running a CPU-only substitute instead (sampling of training groups).
- **Decision 0.4: the 0.003 threshold works for ensembles but cannot be resolved with n = 3 for single
  networks.** The stored seed runs also show that seed 42 is optimistic **on validation** in all 4 ensemble
  families (+0.0027 to +0.0043 AP over seeds 43/44) but not on test. So validation comparisons must be paired
  within a seed.

## 2. Plan items that are wrong or infeasible

**2.1 Rule 1.10 / §6.2: "transaction-connected components of the test set (primary)"**
- Problem: (a) No component, Louvain or group id is stored. `_write_balanced` writes only `prune.pkl` and
  `split_report.json` (dataset/split.py:393-434). split_report.json has the keys
  `['seed','max_group','counts','splits','pruned']`. `data/models/audit/split_v4_audit_noaddr.json` holds no ids either.
  (b) The component unit is likely degenerate. Evidence:
  - One component of 31,834 graphs before the Louvain cut (Paper.md:280, ^d14).
  - split_v4 had to prune 73,271 train graphs (28% of train) that shared 703,946 transactions with
    validation or test (split_report.json `pruned`). Transaction links between assignment groups are therefore
    common.
  - The assignment (split.py:235-290) balances families and file sizes, **not connectivity**. Neighbouring
    groups of a big component each land in test with p ≈ 0.15, and nothing breaks test–test links
    (`_resolve_eval_conflicts` only separates validation from test, split.py:187-232).
  - Hub transactions (Cerber/Locky consolidations; Cerber + Locky = 1,975 of 6,362 test anomalies) can
    therefore join hundreds of test graphs into one component.
  - Not verified numerically: computing it needs the 378 MB `index.pkl` on the HDD while a GNN job runs.
- Proposed change (replacement text for rule 1.10(b)):
  "Cluster bootstrap over the split's assignment groups (the refined Louvain groups of `balanced_split`,
  ≤ 100 graphs, the unit the split assigned at random). Sensitivity check: transaction-connected components
  within the test set. For both, report the number of clusters, the largest cluster as a share of test graphs
  and of test anomalies, and the Kish effective number n_eff = (Σn_k)²/Σn_k². A unit is called degenerate if its
  largest cluster holds > 10% of test anomalies or n_eff < 100. The interval of a degenerate unit is still
  reported, labelled 'dominated by one cluster', together with the interval that leaves that cluster out.
  The same resampled cluster ids are used for every model."
  If W1 finds the components harmless (largest < 2% of test, n_eff > 1,000), keep the plan's order.

**2.2 Rule 1.4 / W5.2: "folds by connected component" for the out-of-fold stacker**
- Same degeneracy risk on validation. Also, `run_ensemble` today uses `StratifiedKFold(shuffle=True,
  random_state=42)` with no groups (evaluation/ensemble.py:173-174). Every stored `valid_cv` number (all
  e_x_y `result.json`) is therefore from non-grouped folds.
- Proposed change: "GroupKFold(5) by validation component if the largest component holds < 20% of validation
  graphs, otherwise by assignment group. Report the transactions shared across folds."

**2.3 §6.1: "Report n = 3 mean ± SD"**
- Problem: with n = 3 the 95% interval of an SD estimate spans ×0.52 to ×6.3 (χ²₂). Seed 42 is
  also biased upward on validation (see 6.4).
- Replacement text: "Report all three values, the mean, the SD and the t-interval of the mean (± 2.48·SD).
  Comparisons on validation are paired by seed: the same seed for both arms."

**2.4 Decision 0.4: "material if validation AP difference > 0.003 (≈ the single-network seed SD)"**
- The measured single-network validation SD is 0.0009–0.0077 (median ≈ 0.004). Ensemble `valid_cv` SD is
  0.0019–0.0026 and ensemble test SD is 0.0005–0.0006 (table in 6.4). For its actual use (re-scoring the
  *same* v_12_1 checkpoint on the exact table, W2.3) there is no seed noise in the comparison, so 0.003 works
  as a practical threshold. It is not a statistical test.
- Proposed clarification (wording only, before the run starts): "measured on the validation AP of the single
  network v_12_1 (same checkpoint, both tables); 0.003 is a practical threshold, not a significance level."

**2.5 §2.5 packing "can cut Tier 2–3 time by 2–4×" (§10)**
- Wrong for this trainer; see section 4 and the recommendation in 3.4. The realistic gain is about 30–35%
  for one GINE + SAGE+AE pair. Remove the 2–4× claim from §10.

**2.6 §6.3 repeated splits "same algorithm, re-pruned and re-audited"**
- Re-pruning needs `transaction_node_keys(path)`, which re-reads the GEXF of every pruned train graph
  (graph_cache.py:420-431). For split_v4 these were 73,271 graphs, the large ones (train p50 66 kB vs test 30 kB;
  train p90 4.4 MB vs test 1.2 MB, split_report.json). The pruned records and `tabular_v*.pkl` are written into
  cache_v4 (`GraphCache.ensure`, graph_cache.py:470-520). That changes the "never changed", checksummed cache
  (runs/DECISIONS.md, standing rules).
- Proposed change: move §6.3 to the cut list after "final-network family hold-out" (or defer it), and add a
  Tier 2 CPU substitute: "group-subsampled training: the tree models on sets v1, v3 and v5 retrained on
  5 random 80% subsets of the train assignment groups; report the AP spread. Test-side split variance is
  covered by the cluster bootstrap." If the author keeps the re-splits, they need a separate cache root plus
  code to read base records from cache_v4 read-only (see 3.5).

## 3. Missing files, predictions or code

1. **GNN seed configs** (do not exist; `ls models/gnn/gine/` shows only `hyperparams_v8_nc.json` and
   `_v8_nc_asof.json`). Create `models/gnn/gine/hyperparams_v8_nc_s43.json`, `_s44`, and the same under
   `models/gnn/encoder/`. Copy `hyperparams_v8_nc.json` and change exactly these keys (pattern verified with
   `diff hyperparams_v5_f3.json hyperparams_v5_f3_s43.json`: 3 lines in both GINE and SAGE+AE):
   - `meta.version` → `v_12_0_s43`
   - `training.seed` → 43
   - `testing.model_path` → `./data/models/v8/gine/v_12_0_s43/best.pt` (or `.../sage_autoencoder/...`)
   - **Do not change `dataset.seed` (42).** It names the cache directory (`GraphCache(seed=dataset.seed)`,
     train_gat.py:53-60; `v{FORMAT}_{tag}_seed{seed}`, graph_cache.py:441). It also seeds the
     100-counterparty sample (`random.Random(f"{seed}:{address}")`, graph_cache.py:148), which the node-chain
     index replays (node_chain_index.py docstring, step 2). Seed 43 there would point to a missing
     `v1_fanout100_seed43` cache, trigger a rebuild from 1.3 TB of GEXF, and misalign `node_chain_v1.npy`.
   - `training.seed` drives `torch.manual_seed` (initialisation, dropout) and the batch order
     (`NodeBudgetBatchSampler(seed=training.seed)`), train_gat.py:109, 125, 208-210. `validation_split` is unused,
     because an external valid folder exists (train_gat.py:139-150).
   - These are config files, not code: commit them in the main repo and pass their path to the frozen `cli.py`
     (the queue already does this for v_12_1).
   - Same pattern for the as-of seeds (W2.8): `hyperparams_v8_nc_asof_s43/_s44.json`.
2. **Tree members:** nothing is missing. All 21 configs and outputs exist (`model.pkl`, `scores_valid.npz`,
   `scores_test.npz`, `result.json`) for v4/v_7_0, v5 v_8_0 and v_8_1, v7 v_10_0, v_10_1, v_11_0 and v_11_1,
   each × {42, 43, 44}. Every one has `dataset.seed` 42 and `training.seed` 42/43/44 (checked by script).
3. **Ensemble configs** `models/ensemble/ensemble_v8_nc_replace_s43.json` (version e_8_7) and `_s44` (e_8_8):
   copies of `ensemble_v8_nc_replace.json` with 9 member paths changed to `_s43`/`_s44`. This is the existing
   pattern (`diff ensemble_v7_f5.json ensemble_v7_f5_full_s43.json`). No code change is needed:
   `run_ensemble` refits the stacker, the F0.5 threshold and the review threshold per config
   (evaluation/ensemble.py:171-182). e_8_7 and e_8_8 do not exist yet (`ls data/models/v8/ensemble`).
4. **Member scores of the new networks.** `scores_valid.npz`/`scores_test.npz` are written lazily by
   `member_scores` (evaluation/ensemble.py:48-82). For a GNN without stored scores it **runs GPU scoring inside
   the `ensemble` command** (v_12_0 timestamps: scores_valid 10:17:35, scores_test 10:18:34, written during the
   e_8_2 step). So either queue a scoring job per network (≈ 2 min GPU each; with tune-threshold + test-gat
   ≈ 5–7 min) before the ensemble, or queue the ensemble step itself as a GPU job.
   - Scores are stored as float64 probabilities from a float32 `exp(log_softmax)`, not logits. Rule 1.5 asks
     for logits; scores near 1.0 lose precision, and the stacker clips at 1e-6 (ensemble.py:85-87). The W5 harness
     should store logits.
5. **Seed-averaged ensemble row (decision 0.2):** no code. The smallest route needs no ensemble.py change: a
   ~30-line script that averages the logits of `v_12_0`, `_s43` and `_s44` (and of each tree member's three seeds),
   writes `scores_{valid,test}.npz` (sigmoid of the mean logit, same `names`/`labels` order) into new dirs such as
   `data/models/v8/gine/v_12_0_seedmean/`, plus member configs whose `testing.model_path` (GNN) or
   `checkpoint_dir`/`meta.version` (tabular) point there, plus one ensemble config.
   - Ensemble run time: CPU minutes. But `split_years` loads the cached test dataset (index.pkl + stat of 43,800
     test files, ensemble.py:137-149, called at 183), so it is not purely in-memory. Treat it as disk-light only if years come
     from `runs/graph_meta.parquet` or `data/models/v7/test_year_med.npy`.
6. **Bootstrap code: none in the repository.**
   - `grep -rIl bootstrap` over the repo (excluding data/assets) finds only Markdown. No `.py` under cli.py,
     evaluation/, models/, dataset/, scripts/ or data/models/ contains "bootstrap".
   - `summarize_v8.py` has no resampling.
   - The memory note says the v8 bootstrap was computed by a scratchpad script ("script was in the scratchpad").
     That scratchpad no longer exists (searched /tmp/claude-1000).
   - So the paper's interval "0.012–0.016" (Paper.md:587, e_8_1 vs e_7_0) and the memory-note interval
     e_8_1 − e_8_2 [0.0021, 0.0036] cannot be reproduced from stored code. W5 must implement the bootstrap and
     recompute both.
   - Recommended implementation (shared indices across models, cheap and exact):
     - Canonical graph order = `graph_meta.parquet` order. Align every model's scores by `names` (all stored npz
       files have `names`).
     - Draw once: `rng = np.random.default_rng(<fixed seed>)`; for each unit (iid graph / assignment group /
       component) draw `counts = rng.multinomial(K, [1/K]*K)` (or integers) for 1,000 resamples. Save the
       cluster draws, not graph indices: a 1000 × 43,800 graph-index matrix is 88 MB even as uint16. Save as
       `reports/bootstrap_draws_<unit>.npz` with the seed, the unit definition hash and K.
     - Per resample, weight w_i = count of the graph's cluster. AP and ROC AUC via
       `average_precision_score(..., sample_weight=w)` and `roc_auc_score(..., sample_weight=w)` (exact for
       resampling with duplicates).
     - Each model's metric vector is then indexed by the same draws, so any pair difference is paired.
     - Cost ≈ 1,000 × ~40 models × 2 metrics × ~15 ms ≈ 20 CPU min per unit; disk-light.
7. **Cluster ids** (rule 1.6 component_id, louvain_id, group_id): nothing is stored, so all must be computed.
   - *Components within test and within validation* (what the bootstrap and the folds need):
     - Read `cache_v4/v1_fanout100_seed42/index.pkl` (378,172,462 bytes, one sequential read). Each meta holds
       the graph's full sorted uint64 transaction keys; the fanout cap never removes transaction nodes
       (graph_cache.py:161-162, 230-232).
     - Select the test stems (= `names` in any `scores_test.npz`). Use the unpruned record: no
       `pruned_transactions` key. Test and validation are never pruned.
     - If a stem has several keys, match (size, mtime) by stat of the split files. That is a 43,800-file
       metadata walk, so run it in a disk slot.
     - Union-find over shared keys (as in group_split.py:21-45). Under 5 CPU min, about 3–6 GB RAM (not verified).
   - *Louvain id / assignment group id:*
     - Re-run `_louvain_groups(transaction_sets, seed=42, max_group=100)` (split.py:111-136) over the train,
       valid, test and excluded graphs (356,302 = 263,219 + 44,482 + 43,800 + 4,801), ordered by file name as
       `split_dataset` does (split.py:325-331), with transaction sets from the same index.
     - louvain_id = the communities before `_refine_groups`; group_id = after it. This needs a ~60-line script,
       because the function returns only the refined groups.
     - **Verification:** re-run `balanced_split` and require an exact match with the folder membership of every
       graph. networkx is now 3.6.1; the version used on Nov 15 is unknown, and Louvain output can change
       across versions.
     - Cost not verified: pure-Python Louvain on ~356k graph nodes plus the shared-transaction nodes. Expect
       0.5–2 CPU h and 8–16 GB RAM, so run under `systemd-run -p MemoryMax=16G`.
     - If it does not reproduce, fall back to components plus a fresh Louvain run on the test subgraph only,
       labelled as such.

## 4. Revised time estimates

Basis:
- v8 histories (computed from `data/models/v8/*/v_12_0/history.jsonl`): GINE v_12_0 ran 46 epochs (best 35),
  9.12 h, median 11.3 min/epoch, epoch 0 30.6 min (cold cache). SAGE+AE v_12_0 ran 54 epochs (best 43), 7.62 h,
  median 8.3 min/epoch.
- Both train at about 8 steps/s (log: GINE 7.9, SAGE+AE 8.3 steps/s, 4,117 steps/epoch).
- Pipeline log: GINE train 01:03→10:11, SAGE+AE 10:18→17:56; tune-threshold + test about 5 min each.
- Earlier seed runs: GINE 6.1–10.1 h, SAGE+AE 7.3–14.6 h (v4/v5 `_s43`/`_s44` histories).

| Item | GPU h | CPU h | Disk-slot h | Basis / note |
| --- | --- | --- | --- | --- |
| GINE v_12_0 s43 + s44 | 18.2 (range 12–22) | – | – (training itself is HDD-bound) | 9.1 h/run; up to 60 epochs × 11.1 min = 11.1 h max warm; +0.3–0.5 h cold first epoch |
| SAGE+AE v_12_0 s43 + s44 | 15.2 (range 14–24) | – | – | 7.6 h/run; v4 seeds took up to 14.6 h |
| Scoring 4 networks (valid + test; tune-threshold, test-gat) | 0.4 | – | – | ≈ 5–7 min each |
| e_8_7, e_8_8, seed-mean ensemble, mean ± SD tables | – | 0.2 | ≈ 0.1 (index load in `split_years`) | ensembles took 10 s–2 min (pipeline_v7.log) |
| **W3.1 total** | **≈ 34 (30–46)** | 0.2 | 0.1 | plan says 36: agrees |
| Packing (§2.5) for one tip seed pair | would save ≈ 5–6 h per seed (unverified) | – | – | needs ≈ 1–2 days of code and tests; see 2.5 |
| Component ids (test, valid) | – | < 0.1 | 0.2 (index read + stat of eval files) | W1 |
| Louvain / group ids + reproduction check | – | 0.5–2 (unverified) | 0.2 | W1, 8–16 GB RAM |
| Bootstrap (iid + 2 cluster units), all models | – | ≈ 1 | – | disk-light |
| W3.3 one re-split (v1, v3 trees) | – | 1–2 | ≈ 5–9 | Louvain + assignment; hard links of 356k files; GEXF re-read for ≈ 73k pruned train graphs (large; at about 50 MB/s, 0.5–0.9 TB ≈ 3–5 h); feature tables; noaddr audit. The address audit re-reads GEXF (≈ 7 h more) |
| **W3.3 three re-splits** | – | 3–6 | **15–27** | over the "≈ 1 day" bar; every disk slot also stalls the GNN queue |
| W3.3 substitute (group-subsampled trees, 5 × {v1, v3, v5} × {plain, fb}) | – | 3–6 | ≈ 0 (cached features) | tree fit 3–12 min each (pipeline_v7.log) |

Why packing gains less than claimed:
- The two configs share the whole data pipeline. `diff` of the encoder and GINE v8_nc configs differs only in
  `model.*` and paths, so one batch stream can feed both models.
- Both models already run at about 8 steps/s alone, so the shared loader is the limit.
- A packed epoch ≈ the slower model's epoch (11–12 min) for max(46, 54) = 54 epochs ≈ 10.5 h, against 16.7 h
  sequential.
- GPU utilisation during training was never recorded, so this estimate is not verified.
- Parameter counts: GINE 182,789, SAGE+AE 221,222 (train logs). No OOM-skipped batches in either history, so
  memory is not the issue.

## 5. Dependencies

- **Needs from W1:** `graph_meta.parquet` with component_id (within split), louvain_id and group_id (section 3.7);
  the cost check of item 13 (this audit's numbers in section 4); the year column (so ensembles need not load the cache).
- **Needs from W5:** the bootstrap module with shared draws (section 3.6), grouped out-of-fold folds (2.2),
  stored logits.
- **Needs from the queue:** 4 GNN training jobs (GINE s43, SAGE+AE s43, GINE s44, SAGE+AE s44), each followed by
  a scoring job; the ensemble jobs after the scoring jobs. The order in §10 is fine. "Never cut half of a seed
  pair" is compatible.
- **Provides to W2:** the seed-config pattern and cost for the as-of seeds (W2.8: ≈ 17 GPU h per seed pair of
  networks, i.e. 9.1 + 7.6 h if the as-of runs behave like the tip runs; v_12_1 so far runs 8 min/epoch warm);
  the warning that seed-42 validation numbers are optimistic (affects decision 0.1/0.3 only if candidates mix seeds).
- **Provides to W5 and the reports:** n = 3 tables for Table 11 S5 and §L2, and the cluster-size distribution
  and n_eff (§6.2).

## 6. Answers already established (for W1 and the paper)

1. **Bootstrap type (W1 item 12):** a plain paired bootstrap over test graphs. The code is not in the
   repository (section 3.6). The paper's "1,000 resamples" cannot be confirmed from code.
2. **split_v4 stores no group, component or Louvain ids (W1 item 10):** split.py:393-434; split_report.json keys
   listed in 2.1.
3. **Louvain settings (CHECK at Paper.md:282):**
   - networkx `louvain_communities` on an unweighted bipartite graph: graph nodes plus one node per transaction
     held by ≥ 2 graphs; default resolution 1; seed 42 (split.py:111-136).
   - Groups over 100 graphs are re-split by Louvain on their own subgraph, with the resolution doubled up to 64;
     a group that never splits stays whole and can exceed 100 (split.py:79-108).
   - Size bins: log-4 file-size buckets, 0 below 16 KiB … 6 at ≥ 16 MiB (split.py:72-76).
   - Assignment: groups shuffled with seed 42, then sorted largest first; each goes to the split whose
     family + size-bucket fill relative to the 70/15/15 target is lowest (split.py:251-276).
   - Validation–test conflicts are moved to train (`_resolve_eval_conflicts`). Train graphs are pruned of the
     shared transactions; a train graph with nothing left is excluded.
   - **Excluded graphs in split_v4: 4,801** (split_report.json `counts.excluded`). Pruned: 73,271 train
     graphs, 703,946 transactions, median pruned share 0.167, 1,243 graphs over half pruned.
4. **"Matching graph-size distributions" (Paper.md:280, ^d14) does not hold for train vs test:** file-size
   p50 66,486 vs 29,530 bytes; p90 4.43 MB vs 1.23 MB; bucket 6 (≥ 16 MiB) 4.4% vs 1.7% of graphs. Validation
   and test match each other (p50 31,278 vs 29,530). Source: split_report.json. The likely cause is that
   conflict graphs were moved to train. Suggested paper wording: "validation and test have matching
   graph-size distributions; train holds more large graphs".
5. **100-counterparty cap (W1 item 7, Paper.md:242 CHECK):**
   - A random sample seeded per target (`random.Random(f"{dataset.seed}:{address}")`, seed 42), drawn per
     transaction with more than 100 address neighbours.
   - Applied at caching, not in the GEXF. The labeled address is always kept. Transaction nodes are never
     dropped. Evidence: graph_cache.py:134-168.
6. **Seed variance evidence (decision 0.4, Paper §L2).** AP from stored scores / result.json. Single networks
   score from `scores_*.npz`; ensembles from `stacked.valid_cv` / `stacked.test`. Values are seeds 42 / 43 / 44,
   then SD (n = 3, ddof 1).

| Model | Validation AP (42 / 43 / 44) | SD | Test AP (42 / 43 / 44) | SD |
| --- | --- | --- | --- | --- |
| GINE v4 v_7_1 | 0.8058 / 0.8024 / 0.7966 | 0.0047 | 0.8076 / 0.8028 / 0.7948 | 0.0065 |
| SAGE+AE v4 v_7_1 | 0.8113 / 0.8082 / 0.8041 | 0.0036 | 0.8140 / 0.8127 / 0.8099 | 0.0021 |
| GINE v5 v_8_0 | 0.8130 / 0.7978 / 0.8036 | 0.0077 | 0.8057 / 0.8004 / 0.8028 | 0.0026 |
| SAGE+AE v5 v_8_0 | 0.8054 / 0.8039 / 0.8039 | 0.0009 | 0.8124 / 0.8088 / 0.8101 | 0.0019 |
| tree v5 v_8_0 / f5 v_11_0 / f5_fb v_11_1 | – | 0.0005 / 0.0004 / 0.0009 | – | 0.0003 / 0.0008 / 0.0007 |
| e_3_0/1/2 (networks only) | 0.8245 / 0.8217 / 0.8207 | 0.0020 | 0.8258 / 0.8233 / 0.8230 | 0.0015 |
| e_4_0/6/7 | 0.8270 / 0.8219 / 0.8234 | 0.0026 | 0.8248 / 0.8237 / 0.8245 | 0.0006 |
| e_6_0/8/9 | 0.8449 / 0.8405 / 0.8426 | 0.0022 | 0.8426 / 0.8414 / 0.8421 | 0.0006 |
| e_7_0/4/5 | 0.8514 / 0.8477 / 0.8497 | 0.0019 | 0.8476 / 0.8475 / 0.8485 | 0.0005 |

   - **Seed 42 is highest on validation in all 8 rows with networks:** ensembles +0.0027 to +0.0043 over the
     mean of 43/44, but −0.0004 to +0.0026 on test. A plausible cause is that development choices (features,
     grids, early-stopping epoch) were made on seed-42 validation. Early stopping on validation AP also makes
     network validation AP a maximum over epochs, which inflates its SD. Consequence: never compare a seed-42
     validation number with a seed-43/44 one; pair by seed.
   - **Is n = 3 enough for 0.003?**
     - *Ensembles:* yes. Test SD ≈ 0.0006, so the SE of a difference of two 3-seed means ≈ 0.0005 and 0.003 ≈ 6 SE.
       Validation SD ≈ 0.002, so 0.003 ≈ 1.8 SE unpaired, more if paired.
     - *Single networks:* no. With SD ≈ 0.005, the SE of the difference ≈ 0.004 > 0.003. n = 3 can show a
       network change of ≥ 0.01 but not of 0.003.
     - Seed-averaging gain (memory note v8-node-chain): +0.005 (SAGE+AE) and +0.007 (GINE) AP for a 3-seed mean
       logit, matching the paper's §L2 wording.
7. **Training cost facts (paper "I/O-bound training"):** GINE 182,789 / SAGE+AE 221,222 parameters; 4,117
   steps per epoch at about 8 steps/s warm, 2.6 steps/s cold (first log line of epoch 0); 11.1 / 8.3 min per
   warm epoch (histories and train logs).
8. **v_12_1 as-of timing so far:** 23 epochs, 4.18 h, median 8.3 min/epoch, with post-reboot epochs at
   26–28 min (history.jsonl). The best validation AP of 0.8283 at epoch 21 matches the memory note.

## 7. Questions only the author can answer

1. Cluster unit: may the primary cluster bootstrap unit become the split assignment group (refined Louvain
   group), with test components as the sensitivity check, if W1 shows the components are degenerate? This
   changes rule 1.10 before the run starts.
2. W3.3: accept replacing the three re-splits with group-subsampled tree training (CPU) and deferring true
   re-splits? If re-splits are kept: may pruned records be added to cache_v4 (it changes `index.pkl` and the
   checksums), or must a separate cache root be written (needs new code)?
3. Packing: agree not to pack the tip seeds (frozen code, comparability with the seed-42 runs)?
4. Seed-42 validation optimism: report the seed-42 validation numbers as they are, or report validation
   results only as 3-seed means once they exist?
5. Is the Louvain reproduction check (exact folder match) required, or are freshly computed groups acceptable
   if networkx 3.6.1 does not reproduce the Nov 15 split?
