# W4 audit — baselines and controls (plan §7)

Auditor: W4. Read-only audit against HEAD 80439c2 (tag paper-baseline-2026-12 = 531a763). No files changed except this one.
Python checks were CPU-only, < 2 min each.

## 1. Summary

- **Verdict: needs changes; nothing is infeasible except W4.3 "published BitcoinHeist code" offline and Elliptic++ (no local copy).**
- **W4.4 is the only item that needs no code.** Table 16 for e_8_1 takes seconds on CPU from stored predictions (computed here: random whites 320 / 28,559 false alarms, exchange customers 12 / 7,737, all other kinds 0; total 332). The review-band category table for e_8_1 is already stored in `data/models/v8/ensemble/e_8_1/result.json` (`review_band.test.by_category`).
- **W4.1 (b) runs from JSON alone, with a different body.** It runs on the shared residual body (2,052 parameters). The *literal* 2024 network is in git: `e0f4a38:models/gnn/gat/model.py`, class `GraphGINConv`, 1,982 parameters on our inputs. Using it means adding about 45 lines as a new architecture.
- **W4.1 (a) needs new code.** No address-only projection and no thesis node-feature mode exist in `dataset/graph_cache.py`. Everything can be derived from cached records (no cache rebuild): about 150–200 lines plus tests, 0.5–1 dev day. The plan must state a per-transaction pair cap, because projected edge counts can reach 2,500 per transaction.
- **W4.2 needs code.** `models/tabular/train_tabular.py` supports only HistGradientBoosting. LR and RF need about 50 lines: an estimator switch, NaN imputation for LR, and log scaling. The CPU cost is under 2 h.
- **W4.3 Tier 1 is cheap**, as full-history analogues: `tgt_received` and `tgt_recv_deg` are already in set v1. The published CSV covers only 2,618 of 43,800 test graphs, so it cannot serve as a feature source. **Tier 2 is a new full-chain REST pass** on the same HDD as the cache, not "the published code": about 2–3 dev days plus about 5–15 h of disk slot. It should be merged with the W2.3 exact as-of pass.
- **W4.5 (i) is small code.** Move `transform("shuffle")` from `perturb_node_chain.py` into `dataset/node_chain.py`, plus a config key (about 40 lines).
- **W4.5 (ii) has a JSON-only route:** GINE with `node_features: typed` and `graph_features: "v5"`. That is exactly what review round 1 asked for ("GNNs with graph-level set v5 as the clean placement control"). The plan's wording, "exactly the same per-node statistics", needs about 100 lines of new pooling code.
- **W4.6 is JSON-only:** all layers instantiate with `typed_chain`.
- **GPU hours.** W4.1 needs 9–19 h (plan: ≤ 16). W4.5 needs 13–18 h (plan: 18). W4.6 needs 34–43 h.

## 2. Plan items that are wrong or infeasible

**2.1 §7.1 "the thesis gives no optimiser or schedule, and the original code had known bugs"**
- Problem: partly wrong. The 2024 code in git does fix an optimiser. Its bugs are concrete and citable.
- Evidence (optimiser): `git show e0f4a38:models/gnn/gat/train_gat.py`, lines 79, 94 and 116. Adam, lr 1e-4, weight decay 5e-4, batch 32, 25 epochs, unweighted `nll_loss`.
- Evidence (bug 1): random node features, line 38: `random_feature = np.random.rand(2)` when the `feature` attribute is missing. The GEXF had no such attribute.
- Evidence (bug 2): `305b090:utils/graph.py` builds the address projection as a `nx.DiGraph` (line 84 `G.add_edge(input_address, output_address, …)`). A repeated (in, out) pair keeps only the last transaction's attributes.
- Evidence (bug 3): the fee is added to both endpoints for every pair (lines 65 and 75), so it is multiplied by the number of outputs.
- Change: replace with "the 2024 code (git `e0f4a38`) trained with Adam (lr 1e-4, 25 epochs) but fed random node features and merged repeated address pairs. We therefore use the published architecture and inputs with the paper's Table 8 training settings."

**2.2 §7.1 (b) "the same network on the typed graph"**
- Problem: ambiguous, and not the same network if run by JSON alone.
- Evidence: `graph_gine` with `hidden_channels 16, num_layers 2, pooling ["max"], graph_features false` builds the residual body (`models/gnn/base.py:54,61,96`). That body has an input Linear, residual + LayerNorm + ELU + dropout, a LayerNorm inside the GINE MLP and trainable ε (`models/gnn/gine/model.py:24-25`), and a 16→16→2 head.
- The 2024 `GraphGINConv` has no input projection, MLP in→16→16 without norm, fixed ε, ReLU+LayerNorm between layers, no residual, max pool, and a 16→32 (LN, ReLU, dropout 0.3)→2 head.
- Parameter counts (CPU check): residual body on `typed_chain` = 2,052; 2024 class with in=12, edge=8 = 1,982; 2024 class with thesis inputs (in=3, edge=6) = 1,719.
- Change: add architecture `graph_gine_2024`, a copy of the `e0f4a38` class registered in `models/gnn/gat/model.py` `ARCHITECTURES` / `build_model`, about 45 lines. Use it for both (a) and (b).
- Fix these inputs for (b) in the text: `node_features typed_chain`, `edge_direction both`, `edge_time_feature time_of_day`, no graph-level features, max pooling only (so no target readout).
- For (a): `edge_direction forward` (the thesis used a DiGraph).

**2.3 §7.1 (a) "address-only graph projected on the fly … capped, rule stated"**
- Problem: no projection exists, and the cap has no rule yet. Pairs per transaction can reach 50 × 50 = 2,500 after `max_tx_fanout 100` (`dataset/graph_cache.py:134-166`), with up to 1,000 transactions per graph. `NodeBudgetBatchSampler` budgets nodes, not edges (`graph_cache.py:637`), so batches of projected graphs can exceed GPU memory.
- Change: "pairs per transaction capped at 100 by a seeded sample (seed 42, keyed by address); pairs that contain the labelled address are always kept; node aggregates are those of the typed graph (not re-aggregated over pairs)".
- Also measure the projected edge distribution in a dry run before queueing.

**2.4 §7.3 Tier 2 "with the published BitcoinHeist code"**
- Problem: there is no local copy of any BitcoinHeist code. A search of `~/Projects`, `~/Downloads` and `~/Documents` found only `data/BitcoinHeistData.csv` and its duplicate `~/Downloads/bitcoinheistdata.csv`. Fetching the code is a download and needs the author's approval.
- The features must be computed for every graph target. The CSV covers 2011–2018 only, has no header, and matches 2,618 / 43,800 test graphs (2,140 / 6,362 anomalies, 478 / 37,438 whites) and 2,859 / 44,482 validation graphs (CPU check).
- Change: "a re-implementation of the six BitcoinHeist features (definitions from Akcora et al. 2020), validated against the published CSV rows of the 2,618 test + 2,859 validation addresses that appear in it, computed by a block-ordered REST pass".
- Merge this pass with W2.3 (both are one ordered pass over blocks ~215k–975k).

**2.5 §7.3 Tier 1 "income, neighbours"**
- Problem: the label "partial baseline" is fine, but the plan does not say these are already computed. Set v1 has `tgt_received` (log total received over the graph) and `tgt_recv_deg` (number of receiving edges) (`models/tabular/features.py:25-26,88`). Both are full-history (≤ 1,000 txs), not daily windows.
- Change: run Tier 1a, an RF/HGB on these 2 cached columns (CPU minutes, no disk pass). Optionally run Tier 1b, daily mean/max per target, which needs a new record feature function in `features.py` and one cache pass (disk slot ≈ 0.5–1.5 h).

**2.6 §7.5 (ii) "readout given pooled summaries (mean and max by counterparty role) of exactly the same per-node statistics"**
- Problem: costly as written, while a reviewer-requested near-equivalent is JSON-only.
- Feature set `v5` = v3 + role-pooled chain statistics (`cd_{sender,receiver,co_output}_{n,mean_logd,max_logd,…}` + `cs_*_{mean_lograte,max_lograte,mean_loglife,recv_share,unspent_frac}`) (`models/tabular/features.py:331-346`). It comes from the same chain passes (`chain_degree.py`, `chain_span.py`) as `node_chain_v1.npy` (`data/models/v8/build_node_chain_features.py:4-7`).
- `graph_features: "v5"` already loads in the GNN dataset (`dataset/graph_cache.py:586-589`). A GINE with typed nodes + v5 instantiates (186,373 parameters, CPU check).
- Review round 1 asked for exactly this (`paper_run/Review 2026-12-05.md:73`).
- Differences from the per-node table: v5 counterparties come from the full GEXF (no fanout-100 sample) and use three roles without co-inputs (`data/models/v7/extract_counterparties.py:5-8`). The stat set also differs (no max loglife, adds service/one-shot fractions).
- Change: "(ii) GINE with typed nodes and graph-level set v5 (same chain passes, pooled by counterparty role); differences in counterparty set and statistics are listed. Optional (ii′): pooled summaries computed from the node table itself."
- Pre-register (ii), not (ii′), as the primary comparison in decision 0.5.

**2.7 §7.5 (i) "GINE retrained on node statistics shuffled within each graph"**
- Problem: the plan does not fix whether the permutation is fixed per graph or redrawn each epoch, or whether validation and test are shuffled too.
- Change: "one fixed permutation per graph, seeded by the graph's address (not the dataset index, unlike `perturb_node_chain.py:79`), applied in training, validation and test".

**2.8 §2.5 / §10 queue order "GINE as-of resume → 2024 GINE (a) → 2024 GINE (b)"**
- Problem: (a) needs the most new code, and rule 1.2 requires it to be committed first.
- Change: queue (b) first (needs only `graph_gine_2024`, or JSON alone), then (a).
- Note: none of the W4 GNN runs can run from `vm-frozen` (the tag). Each run must record the dev commit.

## 3. Missing code, files or predictions

Each item lists the code needed (lines are estimates) and the files it touches.

- **W4.1 (a), projection and thesis features.** In `dataset/graph_cache.py`, add `project_address_graph(record, max_pairs_per_tx, seed)`.
  - Projection inputs: inputs = sources of addr→tx edges, outputs = destinations of tx→addr edges in `record["edge_index"]` with `node_type`. Edge amount = the tx→out edge amount (`edge_values[:,0]`, as in 2024). Fee = tx fee (tx node `x[:,3]`). Time label = bucket of `timestamp`; one-hot followed by GINE's edge Linear is equivalent to an embedding.
  - Node features, all invertible from `x` (signed log1p): average fee = expm1(x3)/expm1(x2); average amount = x4; max time label = scatter-max of edge buckets.
  - Add the new `node_features` mode `thesis` to `NODE_FEATURE_MODES`, `node_feature_dim` and `model_edge_dim`.
  - Add a `DatasetParams` key in `models/gnn/gat/hyperparams.py:83` style (keys are whitelisted there), plus plumbing in `train_gat.cached_dataset`/`input_dims` (`models/gnn/gat/train_gat.py:76-100`).
  - Tests on a toy record.
  - Size: about 150–200 lines, 0.5–1 day.
  - The author must confirm the thesis definitions (§7).
- **W4.1 (a)+(b), 2024 architecture.** Add `graph_gine_2024`, about 45 lines, plus a 2-line registration in `models/gnn/gat/model.py:80,101`.
  - Two configs: `models/gnn/gine/hyperparams_2024_thesis.json` and `…_2024_ours.json`, new `meta.version` and checkpoint_dir.
- **W4.2, LR and RF.** In `models/tabular/train_tabular.py` (only `HistGradientBoostingClassifier`, lines 16 and 106-107), add `training.estimator ∈ {hgb, logreg, rf}`.
  - LR: Pipeline(signed-log1p, SimpleImputer(median, add_indicator), StandardScaler, LogisticRegression(L2, C grid 1e-3…1e2, class weights via the existing `sample_weight`, line 98)).
  - RF: RandomForestClassifier(n_estimators 500, max_depth {None, 24, 12}, min_samples_leaf {1, 5}, n_jobs 12); sklearn 1.9.0 RF accepts NaN.
  - Keep the `TabularModel` wrapper so `evaluation/ensemble.member_scores` writes `scores_{valid,test}.npz`.
  - Size: about 50–70 lines; 4 configs (LR/RF × v1/v5).
- **W4.3 Tier 2, BitcoinHeist pass.** New script under `data/models/w4/`. Reuse the chunk, checkpoint and REST worker skeleton of `data/models/v7/chain_degree.py`.
  - For every day 2013–2026, build the day's transaction DAG and compute length, weight, count, looped, neighbours and income for the 351,501 targets. Aggregate mean/max per target.
  - Validate against the CSV rows of the matched addresses.
  - About 300–400 lines, 2–3 dev days.
- **W4.4, Table 16 script.**
  - `data/models/audit/hard_white_breakdown.py` hard-codes the e_4_0 paths (lines 6-8) and lists split folders on the HDD (last loop).
  - `origin_breakdown.py` (random-white-by-batch year rows) lists `split_v3` folders and globs `scan_topup*` on the HDD.
  - Make one parameterised script (`--ensemble DIR --labels-from MEMBER_NPZ`) that reads `runs/graph_meta.parquet` (white_kind, year) instead of listing directories. About 40 lines.
  - Note: `e_8_1/scores_test.npz` holds `names, scores, tiers`, but no labels. Labels come from `v8/gine/v_12_0/scores_test.npz`, which has the same name order (checked).
- **W4.5 (i), shuffle wrapper.** Add a `ShuffledNodeChainStore` (or `node_chain_transform: "shuffle"`) in `dataset/node_chain.py`, seeded by graph stem. Plumb it through `CachedGraphDataset` (`graph_cache.py:593`) and the hyperparams. About 40 lines plus a test.
- **W4.5 (ii), JSON only.** Config `hyperparams_place_v5.json`: v8_nc with `node_features typed`, `graph_features "v5"`.
- **W4.5 (ii′), optional.** Per-node role flags from the record (sender/receiver/co-input/co-output relative to the target via its tx nodes). Then mean/max per role of `node_chain` rows, concatenated to `data.graph_features` after v3, plus `graph_feature_channels` support (`models/gnn/gat/model.py:84-91`). About 100–130 lines, about 1 day.
- **W4.6, configs.** Three configs (GCN, GraphSAGE, GAT) copied from `models/gnn/gine/hyperparams_v8_nc.json`, with `architecture` changed (GAT: `hidden_channels 32, heads 4, attention_dropout 0.1`, as in `gat/hyperparams_v3.json`). No code.
- **Scores format.** GNN/tabular stored predictions are probabilities only (`scores_*.npz`: names, labels, scores). Rule 1.5 wants logits; that is for W5 to decide; logit = log(p/(1−p)) is lossless up to clipping.

## 4. Revised time estimates

**Basis.** Measured per-epoch seconds in `data/models/*/*/v_*/history.jsonl` (sum of `seconds`):

| Run | Epochs | Hours | Median s/epoch |
| --- | --- | --- | --- |
| v_12_0 GINE `typed_chain` | 46 | 9.1 | 678 |
| v_12_1 as-of (so far) | 23 | 4.2 | 496 |
| v_12_0 SAGE+AE | 54 | 7.6 | 499 |
| v_10_0 GINE typed + v4 graph features | 43 | 4.4 | 305 |
| v_8_2 GINE typed + v3 | 43 | 5.3 | 389 |
| v_8_0 GINE | 43 | 10.1 | 921 (cold or contended disk) |
| D2 GAT v_5_0 | 60 | 10.5 | — |
| D2 SAGE | — | 4.1 | — |
| D2 GCN | — | 2.8 | — |

Training is I/O-bound, so a smaller network does not train faster per epoch. Chain passes: `chain_degree` full chain took about 2.0 h at 137–141 blocks/s near the tip (`data/models/v7/chain_degree_20261121_012200.log`). `chain_span` ran at 65–71 blocks/s (`chain_span_20261121_234644.log`). Tree models: HGB grid trials 6–33 s each (`data/models/v7/tabular/v_11_0/result.json`).

| Item | GPU h | CPU h | Disk slot h | Dev days | Plan said |
| --- | --- | --- | --- | --- | --- |
| W4.1 (a) thesis inputs (cache only, no chain memmap; ~300–450 s/epoch × 40–60) | 3.5–7.5 | — | — | 0.5–1 | ≤ 16 for (a)+(b) |
| W4.1 (b) thesis arch on typed_chain (~500–680 s/epoch × 40–60) | 5.5–11.5 | — | — | 0.2 | |
| W4.2 LR + RF on v1 and v5 (4 models, grids) | 0 | 1–2 | (features cached: index.pkl 378 MB, tabular_v1.pkl 399 MB, tabular_v3.pkl 621 MB, chain_degree_v2.npz 134 MB) | 0.3 | CPU |
| W4.3 Tier 1a (cached columns) | 0 | < 0.2 | — | 0.1 | Tier 1 |
| W4.3 Tier 1b (daily income/neighbours, one cache pass) | 0 | 0.5 | 0.5–1.5 | 0.3 | — |
| W4.3 Tier 2 (six features, REST pass ~215k→975k + per-day DAG) | 0 | 6–15 (inside the pass) | 5–15 (≈ 2–4 h less if merged with W2.3) | 2–3 | Tier 2 |
| W4.4 Table 16 + review band, e_8_1 | 0 | < 0.1 | — | 0.1 | CPU |
| W4.5 (i) shuffled (typed_chain I/O) | 7–10 | — | — | 0.3 | 18 for (i)+(ii) |
| W4.5 (ii) typed + v5 graph features | 4.5–6 | — | — | 0 | |
| W4.5 (ii′) pooled from node table (typed_chain I/O) | 7–10 | — | — | 1 | |
| W4.6 GCN / GraphSAGE (typed_chain) | 6–9 each | — | — | 0 | Tier 3 |
| W4.6 GAT (≈ 3×, D2 basis) | 20–27 | — | — | 0 | |
| W4.7 Elliptic++ | — | — | — | — | deferred |

Totals: Tier 1 W4 is 9–19 GPU h. The W4.5 Tier 2 control is 12–16 GPU h ((i)+(ii)), or 14–20 h with (ii′) instead of (ii). The W4.6 Tier 3 comparison is 32–45 GPU h.

Packing (§2.5) does not exist in code (no multi-model mode in `models/`, `cli.py`, `scripts/`). Only these runs read identical batches: W4.1 (b), W4.6 GCN/SAGE/GAT and W3.1 seed-42 runs (all `typed_chain`, both edges, if v3 graph features are computed for all). (a), (i) and (ii) use different inputs.

## 5. Dependencies

**Needs:**
- W1 `graph_meta.parquet` (white_kind, year, family/category): W4.4 (replaces directory listing) and all baseline rows.
- W1 item 6 (are v5 aggregates of the same four statistics? Evidence above says the passes are the same but the counterparty set and statistics differ): W4.5 (ii) wording.
- W5 harness (`evaluation/revalidate.py`): scoring every W4 model and running both bootstraps.
- W2 fresh-address ensemble: W4.4 second half.
- W2.3 exact as-of pass: share one block pass with W4.3 Tier 2.
- Author decisions in §7.

**Provides:**
- Baseline rows for Table 10 (W5 reports).
- The pre-registered comparisons "2024 GINE vs final ensemble" and "placement control vs per-node statistics" (decision 0.5).
- RF support (W4.2), reused by W4.3 and W5.4 generalisation.
- Table 16 / review-band table for the Results report.

**Disk.** W4.3 Tier 2 and Tier 1b are disk-heavy. bitcoind's datadir is `/mnt/mydrive/bitcoin/data` on `sda` (rotational, the same disk as `cache_v4`; `ps` + `lsblk`). The pass cannot overlap a GNN run without slowing both.

## 6. Answers already established (for W1 / W5)

**2024 thesis code in git:**
- GINE model: `e0f4a38:models/gnn/gat/model.py` (`GraphGINConv`, 2 × GINEConv width 16, global max pool), present 2024-09-03 → replaced by GAT in `0e11c79` (2024-09-23).
- Address-pair projection: `305b090:utils/graph.py:41-84`.
- Thesis inputs: no code in any commit implements [average fee, average amount, max time label]. `git log --all -S max_time / -S avg_fee` has no 2024 hit. The time-label embedding exists only in the Dec 2024 attention model `models/gnn/manual/model.py` (`4e1c41f`), which is not a GINE.

**Table 16 source:** `data/models/audit/hard_white_breakdown_e_4_0.json` reproduces Table 16 exactly.

| White kind | Graphs | False alarms |
| --- | --- | --- |
| Random | 28,559 | 256 |
| Exchange customers | 7,737 | 23 |
| Exchanges | 497 | 0 |
| Lightning | 456 | 0 |
| Miners | 166 | 0 |
| Gambling 10 + service 12 + donation 1 | 23 | 1 |

- "S2" = e_4_0 (`origin_breakdown_e_4_0.json`: AP 0.8248, 280 false alarms, threshold 0.6754).
- The 2020–2022 rates of 1.0–1.1% are whites by sampling batch (`white_2020_v2` 48/4,781, `2021_v2` 51/4,529, `2022_v2` 28/2,564), not by graph year.
- Batches "scan" (11,202) and "unknown" (8,879 = the labelled hard whites) have no year in that table.

**Table 16 for e_8_1** (computed now, in memory; threshold 0.6511):

| White kind | False alarms | Graphs | Rate |
| --- | --- | --- | --- |
| Random | 320 | 28,559 | 1.12% |
| Exchange customers | 12 | 7,737 | 0.16% |
| Exchanges, Lightning, miners, gambling, services, donations | 0 | — | 0% |

Total 332 false alarms, which matches the paper's 332. The final ensemble shifts false alarms further to random whites.

**Review band e_8_1 test** (`result.json`): τ = 0.6511, τ_r = 0.1155.

| Tier | Graphs | Anomalies | Whites | Anomaly share |
| --- | --- | --- | --- | --- |
| Flag | 4,191 | 3,859 | 332 | — |
| Review | 6,290 | 1,812 | 4,478 | 0.2881 |
| Clear | 33,319 | 691 | — | — |

Recall: flag 0.607, flag + review 0.891.

| Category | Recall (flag → flag + review) |
| --- | --- |
| Extortion | 0.383 → 0.840 |
| Illicit service | 0.328 → 0.819 |
| Ransomware | 0.948 → 0.983 |
| Ransomware reported | 0.414 → 0.827 |
| Sanctions (34) | 0.265 → 0.647 |
| Scam | 0.366 → 0.840 |
| Terrorism (43) | 0.023 → 0.581 |
| Theft (255) | 0.188 → 0.745 |

This confirms the paper's 28.8% and §9.4 text for S5.

**Parameter counts (CPU, `sum(p.numel())`):**

| Model | Parameters |
| --- | --- |
| GINE v_12_0 (`typed_chain`, edge dim 8, v3 = 82 graph features, pooling mean/max/target) | 182,789 |
| SAGE+AE (same inputs, encoded 16) | 221,222 |
| GraphSAGE | 179,202 |
| GCN | 130,050 |
| GAT (32 × 4 heads) | 133,250 |

The SAGE+AE settings (`encoded_channels 16`, `reconstruction_weight 0.1`, v3 graph features, `edge_features_to_nodes`) match `models/gnn/encoder/hyperparams_v8_nc.json`.

**BitcoinHeistData.csv:** 2,916,697 rows, no header, 2,631,095 unique addresses, years 2011–2018. Columns (UCI order): address, year, day, length, weight, count, looped, neighbors, income, label. 2,610,246 rows are labelled white. The top families by rows are princetonCerber 9,177, princetonLocky 6,584, paduaCryptoWall 1,894 and montrealCryptoLocker 1,509.

**Other facts:**
- **Feature-set name map:** tree "set v1" = `v_7_0` (feature_set None→v1); set v5 = `v_11_0` / `v_11_1` (fb).
- **Unmounted SSD:** `lsblk` shows an unmounted 931.5 GB SSD (`sdb1`, ROTA 0). This is relevant to §2.5 (packed cache copy off the HDD). Not verified what it holds.
- **Elliptic++:** no local copy (searched `~/Projects`, `~/Downloads`, `~/Documents`, `/` to depth 6). The `~/Downloads/archive*` folders are image datasets. W4.7 stays deferred unless the author approves a download.

## 7. Questions only the author can answer

1. **Thesis input definitions** for W4.1 (a): "average fee" (per transaction of the address, or per pair?), "average amount" (sent + received over the transaction count, as in `avg_transaction_value`?), "max time label" (max bucket id 0–3?). Which thesis section/table defines them, and should the 2024 code's fee double-counting be reproduced or not? (Recommended: not.)
2. **W4.1 (b) architecture:** literal 2024 `GraphGINConv` (recommended, ≈ 45 lines) or the shared residual body configured to 2 × 16 / max pool (JSON only)?
3. **W4.5 (ii):** accept GINE + graph-level set v5 (JSON only, the reviewers' request) as the pre-registered placement control, with (ii′) optional? This must be decided before any W4.5 test score (decision 0.5).
4. **BitcoinHeist:** approve downloading the published BitcoinHeist code (needs your OK), or approve a re-implementation validated against the CSV? Approve merging its block pass with W2.3?
5. **Elliptic++:** approve a download, or keep it deferred?
6. **Pair cap for the address projection** (proposed: 100 pairs per transaction, target pairs always kept).
