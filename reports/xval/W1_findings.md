# W1 audit findings (plan §3, §1.6 graph_meta, §1.7 run ids)

Auditor: W1. Read-only; no GPU; no reads of split folders / cache_v4 records / v8_node_chain / scan dirs.
Single small files read on /mnt/mydrive: `split_v4/split_report.json`, two 2M-row memmap slices of the
tip and as-of node tables (16 MB each). Everything else from the repo and `data/models/**` (root disk).

## 1. Summary

- **Verdict: W1 is feasible and mostly cheap, but needs changes.** Most §3 questions are already answered
  from code and stored outputs (section 6). Item 1 (commit/tag) is already done (runs/STATE.md).
- **Inventory:** every paper-cited D4 run has config, checkpoint/model and per-graph validation+test scores,
  joinable on the graph stem (= target address). **Gaps:** ensembles store test scores only (no validation
  OOF, no labels, no logits); member scores are probabilities, not logits (1,052 GINE v_12_0 test scores are
  saturated at the 1e-6 clip); D1/D2/pilot and all ablation/perturbation numbers have only aggregate JSON/logs;
  **no bootstrap code or output exists anywhere in the repo**.
- **split_v4 does not store group, component or Louvain ids** (split_report.json = counts only; prune.pkl =
  pruned tx keys). They must be computed; component ids are cheap from `cache_v4/.../index.pkl` (one 378 MB read).
- **Wrong in plan/paper:** e_6_1 already swaps *two* v4a models for the two v4 models → **e_6_1b is not needed**;
  Conti adds **zero** labels (all 75 payment addresses are in Ransomwhere) → no "Conti source" to hold out;
  Table 4/D6 total is **55,077** anomaly graphs (15.7%), not 51,077 (14.5%); the "1.5 hops" pilot variant is
  not a larger graph (same graph + per-node chain context); loss formula normalises by Σw, not B;
  validation (stored OOF) prefers **e_8_0** (0.8664) over e_8_1 (0.8651).
- Re-split (item 13) for tree models on sets v1/v3: ≈ 3 h per split (≈ 1.5 h disk slot) → W3.5 feasible
  (< 1 day for 3 splits); v4/v5 re-splits need a 3.7 h GEXF counterparty pass each → exclude.

## 2. Plan items that are wrong or infeasible

| Plan § | Problem | Evidence | Proposed change |
| --- | --- | --- | --- |
| §3.1 | Commit, tag, DECISIONS already done | runs/STATE.md "Done"; tag paper-baseline-2026-12 = 531a763 | Replace with: "graph_meta.parquet (rule 1.6) and the source tables". |
| §3.4, §5.5, §5.7 row e_6_1b | e_6_1 = e_6_0 with **both** v4 members replaced by v4a plain **and** fb (v_10_2 + v_10_3) | models/ensemble/ensemble_v7_f4a.json (members tabular_f4a, tabular_f4a_fb); e_6_1/result.json weights tabular_f4a 0.468, tabular_f4a_fb 0.385 | Delete W2.5 and row e_6_1b. e_8_3 = e_6_1 + GINE as-of (already configured: ensemble_v8_nc_asof.json). Paper CHECK l.685 closes: "two-for-two". |
| §5.7 mirror table | Mirrors differ in member structure: e_8_3 (8 members, v4a, no v5) vs e_8_2 (10 members incl. v4, v5 trees); e_8_5 mirror e_8_1 has v5 trees that e_8_5 lacks | ensemble_v8_nc_gine.json vs ensemble_v8_nc_asof.json | Build exact tip mirrors from stored scores (CPU seconds): m_8_3 = e_6_0 + GINE v_12_0; m_8_5 = e_8_1 minus the two v5 trees. Keep e_8_2/e_8_1 as secondary comparisons. (Coordinate with W2 auditor.) |
| §3.5 / §5.2 | Parenthetical is right, so W2.2 tests something fixed by construction | build_node_chain_asof.py:50-56: d_asof = max(d·age/life,1), life_asof = clip(age,1,life), lograte = log(d_asof/life_asof) (= tip unless clamped), recv_share = recv/d (identical). Slice check (2×2M rows): logd changed 31%, loglife 30%, **lograte 1.7–3.0%** (clamp cases), **recv_share 0%** | W2.2 → "score v_12_1 with logd/loglife restored to tip values" (measures what the approximation removes), or drop. |
| §3.10, rule 1.6 | "verify that split_v4 stores group, component and Louvain ids" — it does not | split_report.json keys: seed, max_group, counts, splits{graphs,file_bytes,size_buckets,families}, pruned; dataset/split.py:393-433 writes nothing else; prune.pkl = {train stem: pruned tx keys} | Compute (section 3, §1.6 table). |
| §3.9, §8.4 LOSO, §11 gate | Conti contributes no label: read_conti → 75 ransom_payment addresses, **all 75 already in Ransomwhere (family Conti)**, skipped as already_labeled; no raw label has prefix `conti` in split_v4 | index/external_labels.py:314-325; extra_labels_v2.json sources = realcats 27,147 / graphsense 672 / sanction 147 / ofac 28; split_report families: only `ransomwhereConti` (72/15/15 graphs) | Remove "Conti" as a source from Table 3, LOSO and the author gate; the Conti family is Ransomwhere-labelled (CC BY 4.0). The Conti repo itself is CC BY 4.0 (data/external/conti/LICENSE). |
| rule 1.4, §4.2, §4.3 | Published τ/τ_r come from **StratifiedKFold(5, shuffle, random_state=42)**, not group folds; group-aware folds will change τ, the 3,859/332 counts and the review band | evaluation/ensemble.py:166-172 | Acceptance gate must recompute with the original folds; group-aware OOF is a new, labelled re-analysis. Also note GNN validation AP is in-sample for epoch selection (GINE v_12_0 valid 0.853 vs test 0.847), which OOF stacking does not remove. |
| rule 1.6 "era weight" column | Era weights are subset-dependent (white weight = anomaly share / white share per year bin of the evaluated set) | evaluation/time_match.py:18-35 | Store `year_med` and `year_bin` in graph_meta; compute weights inside the harness per evaluated subset. |
| §1.10 cluster bootstrap | Component structure of the test set is unknown; groups are ≤100 graphs but adjacent groups can land in the same split, so components may be large | dataset/split.py:235-290 (assignment per Louvain group, conflicts moved to train) | First W1 computation: component-size distribution of valid and test; if one component dominates, make Louvain the primary cluster unit. |
| §3.0 "logits" (rule 1.5) | Stored member scores are P(anomaly) float64; ensemble clips to [1e-6, 1-1e-6] before logit | evaluation/ensemble.py:85-87, 79; saturated test scores: GINE v_12_0 1,052, SAGE+AE v_12_0 414, GINE v_10_0 741 | Reproduce stackers with the same clip (exact); true logits for old runs only via GPU re-score — not needed for the gate. New runs should save logits. |
| §3.12 "10 false-alarm rates of Figure 7" | Grid is 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5; paper text says "0.1% to 5%" | report/paper_notes_data.py:69 | Use this list; fix the paper caption or restrict the figure. |
| §3.12 "bootstrap type" | No bootstrap code/output in the repo (grep "bootstrap" in *.py/*.sh: none); the 0.012–0.016 interval came from a scratchpad script (memory v8-node-chain) | grep | W5 must implement and re-derive; paper ^x4 interval is "not recomputable" until then. |
| §1.7 aliases | Existing ids collide across kinds/datasets: v_12_0 = GINE and SAGE+AE; v_8_0 = GINE, SAGE+AE and tabular(v3); v_4_0 = 5 D1 models; v_6_0 = tabular v1 and SAGE+AE | data/models tree | RUN_INDEX alias key = run directory path (e.g. `v8/gine/v_12_0`), never the bare id. |

## 3. Missing files, predictions or code

- **Ensemble validation predictions** (all e_*): not stored; deterministic to recompute from member
  `scores_valid.npz` + stacker.pkl + StratifiedKFold(rs=42) (CPU seconds). Ensemble `scores_test.npz` has no labels
  (join via graph_meta or a member npz; same name order, checked for e_8_1 vs v_12_0).
- **e_8_3**: config only (pending v_12_1). **v_12_1**: best.pt/last.pt/history, no scores (training now).
- **D1** (`data/models/{sage,gat,gcn,sage_autoencoder}/v_4_0[_fb]`, `tabular/v_4_0[_fb]`), **D2** (`v2/*/v_5_0*`),
  **D3 GNN-free parts**, **pilot** (`pilot/sage_autoencoder/pilot_hop*`): checkpoints + test.jsonl/result.json only,
  no per-graph scores → class (d) "verify from stored log", as the plan says.
- **Ablations / Table 14 / X10 / X15** (hub, co-spend, coarsening, year control, v4a 3 seeds, family hold-out of trees):
  aggregate JSON in data/models/v7/*.json, v6 logs; per-graph test scores only in
  `v7/chain_degree_scores_{base,degree}.npy` (1×43,800) and `v7/chain_union_scores_*.npy` (43,800; order assumed = test
  name order, not verified). No validation predictions.
- **Perturbations (Table 12)**: `v8/{gine,sage_autoencoder}/v_12_0/perturb_node_chain.json` aggregates only.
- **Bootstrap code**: missing (see §2).
- **graph_meta inputs not stored anywhere**: component_id, louvain_id, group_id, target_exposed (split_v4; the only
  exposure flags are D3: `audit/test_exposure_flags.npz`, 34,523 graphs), no_overlap for **validation**
  (test only: `v7/test_shared_with_train.npz`, shared==0 → 7,963 ✓), exact first/last block.
- **Tabular runs have no config snapshot** (result.json holds version, feature_set, family_balance, trials only);
  GNN runs do (`run.json`). RUN_INDEX should point to the config at tag 531a763.
- **Train labels are not in any local file** (only valid/test npz). Source: `cache_v4/.../index.pkl` meta["label"]
  or a join of stems to the label tables (verify against split_report family counts).

### Inventory (paper-cited runs). V/T = scores_valid/scores_test.npz (keys names, labels, scores); all join on `names` = GEXF stem = target address (unique across splits: audit duplicate_addresses 0).

| Paper use | Id (dir under data/models) | Config | Checkpoint | Valid preds | Test preds |
| --- | --- | --- | --- | --- | --- |
| S5 final | e_8_1 (v8/ensemble) | ensemble/ensemble_v8_nc_replace.json | stacker.pkl | recompute | scores_test (names, scores, tiers) |
| Table 11/14 | e_8_0, e_8_2 | ensemble_v8_nc.json, ensemble_v8_nc_gine.json | stacker.pkl | recompute | yes |
| Table 13 | e_8_3 | ensemble_v8_nc_asof.json | — | — | — (pending) |
| S4 | e_7_0; seeds e_7_4, e_7_5 (v7/ensemble) | ensemble_v7_f5.json, _full_s43/_s44 | stacker.pkl | recompute | yes |
| S3 | e_6_0; seeds e_6_8, e_6_9 | ensemble_v7_f4.json, _full_s43/_s44 | yes | recompute | yes |
| Table 13 | e_6_1 | ensemble_v7_f4a.json | yes | recompute | yes |
| Table 14 | e_6_2..e_6_7, e_7_1, e_7_6 | ensemble_v7_*.json | yes | recompute | yes |
| S2 / review band | e_4_0; seeds e_4_6, e_4_7; e_4_5; fb e_4_3, e_4_4 (v5/ensemble) | ensemble_v5*.json | yes | recompute | yes |
| S1 | e_3_0, e_3_1, e_3_2 (v4/ensemble) | ensemble_v4(_s43/_s44).json | yes | recompute | yes |
| D3 | e_2_0 (v3/ensemble) | ensemble_v3_wave2.json | yes | recompute | yes |
| GINE / SAGE+AE final | v8/gine/v_12_0, v8/sage_autoencoder/v_12_0 | gnn/{gine,encoder}/hyperparams_v8_nc.json + run.json | best.pt | V | T |
| GINE as-of | v8/gine_asof/v_12_1 | gine/hyperparams_v8_nc_asof.json | best.pt, last.pt (ep 22) | — | — |
| GNN f4 | v7/{gine,sage_autoencoder}/v_10_0 | */hyperparams_v7_f4.json | best.pt | V | T |
| GNN f3 (+seeds, fb) | v5/{gine,sage_autoencoder}/v_8_0[_s43,_s44], v_8_2 | */hyperparams_v5_f3[_s43,_s44,_fb].json | best.pt | V | T |
| GNN f2 (+seeds) | v4/{gine,sage_autoencoder}/v_7_1[_s43,_s44] | */hyperparams_v4_f2*.json | best.pt | V | T |
| GNN D3 | v3/{gine,sage_autoencoder}/v_6_1 | */hyperparams_v3_f2.json | best.pt | V | T |
| Tree v1 (+seeds) | v4/tabular/v_7_0[_s43,_s44] | tabular/hyperparams_v4[_s43,_s44].json | model.pkl | V | T |
| Tree v2 | v4/tabular/v_7_1 | tabular/hyperparams_v4_f2.json | model.pkl | V | T |
| Tree v3 / v3 fb (+seeds) | v5/tabular/v_8_0*, v_8_1* | tabular/hyperparams_v5_f3[_fb][_s43,_s44].json | model.pkl | V | T |
| Tree v4 / v4 fb (+seeds) | v7/tabular/v_10_0*, v_10_1* | tabular/hyperparams_v7_f4[_fb]*.json | model.pkl | V | T |
| Tree v4a / v4a fb | v7/tabular/v_10_2, v_10_3 (no seed repeats) | tabular/hyperparams_v7_f4a[_fb].json | model.pkl | V | T |
| Tree v5 / v5 fb (+seeds) | v7/tabular/v_11_0*, v_11_1* | tabular/hyperparams_v7_f5[_fb]*.json | model.pkl | V | T |
| D1 / D2 / pilot | see §3 bullets | run.json snapshots; models/gnn/*/hyperparams{,_v2}.json, models/pilot/*.json | best.pt / model.pkl | — | test.jsonl metrics only |

Configs not run / no outputs: e_1_0 (ensemble_v3.json), e_5_0 (ensemble_v6.json), v6 GNNs (best epoch 1, no scores).

## 4. Revised time estimates (W1)

| Item | GPU h | CPU h | Disk-slot h | Basis |
| --- | --- | --- | --- | --- |
| Inventory + RUN_INDEX.csv | 0 | 0.5 | 0 | all local (this audit did most of it) |
| Ensemble OOF/validation recompute for all e_* | 0 | 0.1 | 0 | LR on ≤11 columns × 44,482 rows |
| graph_meta core (ids, split, label, family, category, source, white_kind, year, size, no_overlap test) | 0 | 0.3 | 0.1 | one read each of cache_v4 index.pkl (378 MB) and tabular_v1.pkl (399 MB); RAM est. 4–6 GB (not measured) |
| component_id (valid, test, global) + test-only Louvain | 0 | 0.3 | (same read) | union-find over tx keys; Louvain on ≤44k graphs |
| target_exposed + validation no_overlap | 0 | 0.2 | 0.2 | one pass over v7_counterparties chunks (574M rows; size not measured, est. ~12 GB) |
| exact split group_id (re-run `_louvain_groups` on all 356,302 inputs) — optional | 0 | 1 | 0.5–1 | 4,801 excluded graphs are not in cache_v4 → read their GEXF `<nodes>` part; split_v4 run took 65 min incl. linking (data/models/v4/pipeline_v4.log 20:51→21:56) |
| exact first/last block — optional, recommend approx | 0 | 0.2 | 1–2 | record pass over 351k .pt; approximation from year_first/year_last + block_times (as build_node_chain_asof.py does) costs nothing |
| Source tables (membership, year×family×source×split) | 0 | 0.3 | 0 | data/external/* local |
| Parameter counts / print(model) | 0 | done | 0 | built on CPU (section 6) |
| Re-split cost check (item 13) | 0 | done | 0 | section 6, item 13 |

Total W1 ≈ 3–4 CPU h + ≈ 0.5 h disk slot (+1–3 h if the optional exact items are wanted). Fits "days 1–2".

## 5. Dependencies

- Needs from orchestrator: a disk-light slot for the two pickle reads (cache_v4 index.pkl, tabular_v1.pkl) and a short
  disk slot for the v7_counterparties pass; author answers (section 7).
- Provides to **W5**: graph_meta (component/louvain ids for group-aware folds and cluster bootstrap; year/year_bin;
  white_kind; source; no_overlap; target_exposed), RUN_INDEX with run-dir aliases, the clip rule for logits, the original
  fold rule for the gate, stored validCV numbers (section 6.3), FAR grid.
- Provides to **W2**: drop e_6_1b; tip mirrors must be rebuilt; as-of column facts (W2.2 redesign); v5a is buildable from
  an exact pass that emits per counterparty at height h: tx, recv and first block (life = h − first + 1, unspent = recv==tx).
- Provides to **W3**: re-split cost (v1/v3 only), the split algorithm parameters, seeds of existing members.
- Provides to **W4**: feature tables for LR/RF (tabular_v1/v3.pkl + chain tables), white_kind for Table 16,
  Real-CATS / source flags for "test without Real-CATS".

## 6. Answers already established

### 6.1 Model facts (item 2)
- **Parameter counts (built on CPU from the configs, = training logs):** GINE v_12_0 **182,789**
  (input 1,664; 3 GINEConv 103,299; norms 768; W_g 10,880; head 66,178); SAGE+AE v_12_0 **221,222** (autoencoder 42,532).
  Logs: data/models/v8/gine/train_v_12_0.log, data/models/v8/sage_autoencoder/train_v_12_0.log ("Model …: N parameters").
  The report's 179,973 / 217,761 are the f2 networks v_7_1 (7 node, 65 graph features) — CHECK l.402 confirmed.
- **GINE layer** (models/gnn/gine/model.py:131-133; PyG gin_conv.py:204): MLP = Linear(128,128) → **LayerNorm** (not BatchNorm)
  → ReLU → Linear(128,128); `train_eps=True`; edge features projected by Linear(8,128) and added to x_j, **ReLU inside the
  sum** ((x_j + e_ji).relu(), add aggregation), out = MLP((1+ε)x_i + Σ). Block: x ← x + Dropout(ELU(LayerNorm(conv(x))))
  (models/gnn/base.py:95-96), 3 blocks, width 128, dropout 0.3. Inputs: 12 node dims (typed 7 + 4 chain stats + known flag),
  8 edge dims.
- **W_g** = Linear(82,128) → LayerNorm → ReLU (base.py:59-60); width 128 ✓ (CHECK l.428). Readout = mean, max, target
  (sum of target-masked nodes) + W_g → head Linear(512,128) → LN → ReLU → Dropout(0.3) → Linear(128,2) → log_softmax.
- **Loss** (models/gnn/gat/train_gat.py:227-234, 300-308): class weights w_c = N/(2·N_c) on training counts
  (anomaly 263,219/(2·42,031) = 3.131; white 0.595); `NLLLoss(weight=w)` with default reduction = **Σ w_yi·(−log p) / Σ w_yi**
  (not 1/B; paper ^m9e formula must change). SAGE+AE adds λ·MSE(decoded, x) with **λ = 0.1**, mean over nodes × 20 input dims
  (12 node + 8 mean incoming edge features, `edge_features_to_nodes`), training mode only (models/gnn/encoder/model.py:65). Family-balanced variant: Σ w·s·nll / Σ w·s.
- Training wall time (history.jsonl): GINE v_12_0 46 epochs 9.1 h; SAGE+AE v_12_0 54 epochs 7.6 h; v_12_1 23 epochs 4.2 h.

### 6.2 Stackers (item 3) — LogisticRegression(C=1, lbfgs) on clipped logits, fit on all validation (ensemble.py:165-173)
- **e_8_1**: GINE nc 0.2952, SAGE+AE nc 0.1764, **tree v5 plain (v_11_0) 0.3726**, v5 fb (v_11_1) 0.0991, v4 0.0214,
  v4 fb 0.0458, v3 −0.1068, v3 fb −0.0382, v1 0.0374; intercept −1.1874; **τ = 0.6511, τ_r = 0.1155**. Paper ^x2b
  (0.37 / 0.30 / 0.18) confirmed; 0.37 = plain v5. Coefficients scale member logits of different spread → not importance shares.
- **e_6_1**: SAGE f3 0.0261, GINE f3 0.2861, v3 −0.0962, v3 fb −0.1565, v1 0.0374, v4a 0.4681, v4a fb 0.3849; b −1.2876; τ 0.6709; τ_r 0.1001.
- **e_7_0**: SAGE f3 0.0004, GINE f3 0.2677, v3 −0.1480, v3 fb −0.1224, v1 0.0125, v4 0.1309, v4 fb 0.0264, v5 0.5766, v5 fb 0.2154; b −1.2232; τ 0.6517; τ_r 0.1061.
- **e_4_5** (= e_4_0 stacker): SAGE f3 0.0630, GINE f3 0.3437, v3 0.2492, v3 fb 0.1864, v1 0.0771; b −1.2790; τ 0.6754; τ_r 0.0891.
- e_8_1 test reproduces: AP 0.86171, AUC 0.95548, TP 3,859, FP 332, review 6,290 graphs (1,812 anomalies, 11.96% of whites),
  flag+review recall 0.8914, era-neutral AP 0.8446 (result.json).

### 6.3 Validation evidence for test-guided choices (stored `stacked.valid_cv`, non-grouped folds)
validCV AP: **e_8_0 0.86644 > e_8_2 0.86512 ≈ e_8_1 0.86511** (test 0.8609 / 0.8589 / 0.8617); e_7_6 0.85160 > e_7_0 0.85135 ≈
e_7_1 0.85131; e_6_5 0.84524 > e_6_0 0.84487 > e_6_4 0.84439; e_4_0 0.82697 ≈ e_4_3 0.82695 > e_4_4 0.82615; e_6_1 0.84190 < e_6_0.
Validation alone would have picked e_8_0, e_7_6 and e_6_5 (all differences ≤ 0.0013) → decision 0.3 (fewer members if not
separated) decides; this directly feeds Paper CHECK l.499.

### 6.4 Items 4–8
- **Item 4**: two-for-two (section 2). **Item 5**: section 2; as-of height from `year_last` (day resolution, fractional
  year + yday/366) via block_times; 3,473,891 nodes "first seen after the graph's height"; ~69% of nodes unchanged on the slices
  (memory: 71%).
- **Item 6 (set v5)**: per counterparty (one row per distinct counterparty and role, summed amount and ntx;
  extract_counterparties.py:1-14) with d = tip tx count, life = last − first + 1, lograte = log(d/life), loglife, share = recv/d,
  unspent = (recv == d); v5 cs_* = mean/max lograte, mean loglife, mean recv share, unspent share per role
  (ablation_chain_shape.py:36-91). Same four statistics as the node table → **v5a is buildable** from an exact pass emitting
  tx, recv, first at height h. Roles used in v4/v5/v4a: **sender, receiver, co_output; co-inputs are NOT used**
  (ablation_chain_degree.py:31). v4 cd_*: n = log1p(count), mean/max log1p(degree), service_frac (degree ≥ 1000), one_shot_frac
  (≤ 2), service_value (amount-weighted); natural logs. Counterparties are uncapped (from GEXF), unlike GNN nodes.
- **Item 7 (cap)**: at caching (dataset/graph_cache.py:134-166, build_record), not in the GEXF; per transaction with > 100
  distinct address neighbours (inputs and outputs together) a random sample with `random.Random(f"{seed}:{address}")`,
  seed 42 (cache v1_fanout100_seed42); **target always kept** and counts within the 100; transaction nodes always kept.
- **Item 8**: D1 = split_all (79,298/17,411/16,658). Family-balanced D1 runs selected the epoch by `val_macro_family_ap` on the
  **validation directory** split_all/valid (17,411 graphs): data/models/sage/train-gat_v_4_0_fb.log "(directory)",
  sage/v_4_0_fb/best.json (epoch 8, 0.4864). Not test → CHECK l.692 closes.

### 6.5 Item 9–11 data and split facts
- **Table 4** (split_report.json; train log data/models/v8/gine/train_v_12_0.log): train 263,219 / **42,031 (15.97%)**;
  valid 44,482 / **6,684 (15.03%)**; test 43,800 / 6,362 (14.53%); total 351,501 / **55,077 (15.67%)**. Paper Table 4 total and
  D6 "51,077" disagree. Excluded from split_v4: **4,801** train graphs with every transaction shared (split_report counts).
  Realised fractions 74.9/12.7/12.5% (target 0.70/0.15/0.15; conflicts moved to train).
- **Every test (and validation) family is in train** on split_v4: audit/split_v4_audit_noaddr.json
  `families_unseen_in_train: {}`; recomputed from split_report with evaluation/families.family_of: 0 missing. 36 test families ≥ 10 ✓.
- **Merged label table**: BitcoinHeist 20,848 unique anomaly addresses (41,412 rows; paper says 20,849); Ransomwhere 11,178
  (4,565 not in BH, 6,613 in BH; snapshot newest record 2024-10-27; 8,240 with transactions, 2,938 without);
  extra_labels_v2 27,994; extra_labels_v3 124,918; pairwise overlaps 0 → **178,325 unique anomaly addresses**; hard whites
  99,824, 0 overlap with anomalies. "10,454" not found (question).
- **Miner whites 7,679** = hard_whites_v3 white_category "miner": GraphSense TagPack miners.yaml 7,461, miners_additional 203,
  walletexplorer 15 (deliberate service whites). The "never sampled" rule only skips the **coinbase transaction** of each
  sampled block (index/block_scan.py:78, utils/graph.py:296-299); there is no mining-pool detection → paper D5 overstates.
- **Real-CATS**: 27,147 anomaly labels → graphs 20,323 / 3,473 / 3,283 (train/valid/test); benign exchange_customer 85,426
  labels → white graphs 65,598 / 7,306 / 7,737. White kinds in test: block-sampled 28,559, exchange_customer 7,737, exchange 497,
  lightning 456, miner 166, other 23. Non-hard whites total 207,693 graphs vs Table 3 "201,445 block-sampled" (unexplained 6,248;
  likely provider/top-up lists — not verified, lists are in scan* dirs).
- **Conflict rule**: code keeps the existing label/white sample and skips the new one (external_labels.py:319-330;
  skipped white_sample 15 in v2, 74 in v3; hard whites skipped 436 white_sample, 7 already_labeled) — paper D5 says "dropped".
- **Item 11**: hub counts — ablation_counterparty.json `hub` test AP **0.8396** (valid 0.8368) → "0.840";
  hub_leak_check.json `all` test **0.8391** (valid 0.8396) → "0.839 (validation 0.840)". Two runs; train-only 0.7555.
  **Pilot** (index/pilot.py:1-25, models/pilot/pilot.json): hop1 = existing D2 graphs (AP 0.7015); **hop15 = the same graphs**
  plus whole-chain context on each counterparty node (tx count, lifetime, hub flag > 200 tx, known flag; ≤ 300 counterparties by
  flow) — AP 0.6858, *not larger*; hop2 = hop15 + ≤ 10 transactions of each of the top 30 non-hub counterparties inside
  [first tx, last tx + 7 days] — AP 0.7066. 17,250 graphs, non-ransomware categories, test 1,500 anomalies / 3,000 whites.
  hop15 is an early negative per-node-context result; the paper should say so.

### 6.6 Item 12 appendix material (sources)
- Graph-level sets: models/tabular/features.py (v1 = 34 VISIBLE, v2 +31, v3 +17 = 82, v4 +18 cd_ = 100, v5 +15 cs_ = 115,
  v4a = v3 + 21 ca_ = 103); GNN graph-feature input = signed log1p, NaN→0 (features.py:126-133). "Time to empty" =
  `drain_lag_log` (features.py:312, last spend − last receive, days) is in v3.
- **White sampling** (index/block_scan.py:74-111): blocks start..end every `step` (e.g. base 215,000–556,000 step 7; rounds in
  hyperparams `extra_white_samples` with own seeds 43–56, provider round seed 45); per block 16 non-coinbase transactions drawn
  with Random("white-txs:{h}"), candidates = all input and output addresses, labelled anomalies excluded, then 2 addresses drawn
  with Random("{seed}:{h}").
- **Split** (dataset/split.py:79-290): bipartite graph of graphs and shared transactions (tx held by > 1 graph), **unweighted**,
  `louvain_communities(seed=42, resolution=1)` on the whole graph (not "components first"), groups > 100 graphs re-split by Louvain
  on their subgraph with resolution doubling 1→64; groups shuffled (Random(42)), sorted by size, each assigned to the split with
  the lowest relative fill over its families and 7 log-4 file-size buckets (< 16 KiB … ≥ 16 MiB; size = GEXF bytes, not nodes);
  valid/test conflicts moved to train (greedy); train graphs pruned of shared tx (73,271 graphs, 703,946 tx); fully shared → excluded.
- **Era-neutral**: year = `year_med` (median edge timestamp, fractional year); bins [≤2012], 2013 … 2022, [2023–2026], NaN own bin;
  whites weighted anomaly-share/white-share per bin (time_match.py:15-35).
- **Tree grid**: GRID (4) for set v1, GRID_WIDE (8) otherwise; HGB max_iter 2000, early stop on 10%, n_iter_no_change 50,
  class-balanced sample weights × family weight n^−0.25 rescaled to mean 1 over anomalies (train_tabular.py:24-39, 98-117;
  families.py:96-116). Selected settings per member: printed in this audit's command output (e.g. v_11_0: lr 0.05, 63 leaves,
  L2 3, min leaf 100, max_features 0.5; v_11_1: lr 0.02, 255 leaves, L2 1, min leaf 40).
- 36 families: `family_of` strips the source prefix, so e.g. princetonLocky + ransomwhereLocky = Locky; case-sensitive
  (realcatsRecoveryScam ≠ realcatsRecoveryscam).

### 6.7 §1.6 graph_meta: where each column comes from

| Column | Source | Cost |
| --- | --- | --- |
| graph_id, split | v7/chain_shape_features.npz `stems` (all 351,501) + valid/test names in any member npz; train = rest | local, seconds |
| label, family, category | valid/test: member npz `labels`; train: cache_v4 index.pkl meta["label"] (or label-table join, check vs split_report) | 378 MB read |
| source (precedence) / source membership | raw-label prefix; membership by joining stems to BitcoinHeistData.csv, ransomwhere.json, extra_labels_v2/v3.json, hard_whites_v3.json | local |
| white_kind | hard_whites_v3.json white_category, else block_sampled (round from scan*/white_*.json later) | local (+ small files) |
| year_med/first/last | cache_v4/tabular_v1.pkl (keys (stem,size,mtime[,prune digest])); test year_med also v7/test_year_med.npy | 399 MB read |
| first/last block | approx: year_first/last → v7_chain_span/block_times.npy (as build_node_chain_asof.py:61-75); exact: record pass | free / 1–2 h disk |
| component_id | union-find over index.pkl meta["transactions"] (unpruned keys exist for all split_v4 graphs; pruned train records carry the digest) | same read, minutes |
| louvain_id / group_id | not stored; test/valid-only Louvain is cheap; exact split groups need a rerun incl. the 4,801 excluded graphs | minutes / ~1–2 h |
| no_overlap | test: v7/test_shared_with_train.npz (7,963 ✓); valid: v7_counterparties pass | disk slot ~0.2 h |
| target_exposed | not computed for split_v4 (audit ran "noaddr"); address_hash(test stem) ∈ train counterparty hashes | same pass |
| size | index meta num_nodes/num_edges/full_nodes; GEXF bytes from the split manifests | same read |
| era weight | compute per subset in the harness (store year_bin only) | — |

### 6.8 Item 13 — re-split cost (per re-drawn split, v1/v3 tree models)
Input transaction sets from cache_v4 index.pkl (no GEXF; 4,801 excluded graphs can simply be left out of a re-draw of the
351,501). Steps: `balanced_split` new seed (Louvain + assignment, est. 0.5–1 h CPU, RAM not measured) → hard-link folders
(metadata ops, ~10 min) → pruned train records via `GraphCache._build_pruned` (~68k records took ~74 min,
data/models/v4/build_cache.log) → tabular v1/v3 rows for moved/pruned graphs (record reads, est. 20–40 min) → audit noaddr
(~10 min) → trees (v1 0.6 min, v3 2.3 min per fit; result.json trials). ≈ 3 h per split, ≈ 1.5 h of it disk-heavy; 3 splits ≈ 9–10 h.
v4/v5 would need counterparty rows that honour the new pruning: extract_counterparties took 221 min over all GEXF
(v7/extract_counterparties.log) → exclude v4/v5 or use unpruned rows labelled approximate. Cache index.pkl is rewritten by
cache builds → never run two cache builders at once.

## 7. Questions only the author can answer
1. Table 4 / D6: total anomaly graphs 55,077 (data) vs 51,077 (paper) — typo? Overall anomaly share then 15.7%, not 14.5%.
2. Drop the Conti row from Table 3 (it adds no address; Conti family comes via Ransomwhere), and drop Conti from the gates?
3. Conflict rule wording: code keeps the existing white sample/label and skips the new one; paper says "dropped".
4. The "201,445 block-sampled whites" vs 207,693 non-hard white graphs; and the origin of "10,454" Ransomwhere addresses.
5. "1.5 hops" pilot: present hop15 as an early per-node chain-context pilot that did not help (AP 0.686 vs 0.701)?
6. Keep published τ/τ_r (non-grouped folds) for the retrospective headline and use group folds only for new selections?
7. Approximate first/last block (day resolution) acceptable in graph_meta, or pay for the exact record pass?
8. Mining-pool sentence in D5: reword to "coinbase transactions are never sampled; known miner addresses are service whites"?
