# W2 findings: fresh-address (as-of) track, plan §5, decisions 0.1 / 0.3 / 0.4

Auditor: W2. Read-only audit of `paper_run/Run plan.md` §5 against the repository at HEAD 80439c2 (tag
paper-baseline-2026-12 = 531a763). No files were changed except this one. CPU checks only. Three
1M-row slices of the two node tables were read through memmap, about 50 MB in total.

## 1. Summary

- **Verdict: needs changes.** W2.1, W2.3, W2.4, W2.6 and W2.8 can be done. W2.5 (e_6_1b) is unnecessary and should be dropped. The validity check in W2.2 cannot show what it is meant to show. In the W2.7 ladder, three of the four tip mirrors are not matched.
- **e_6_1 already swaps both v4 trees for v4a twins.** Its members are `tabular_f4a` (v_10_2, plain) and `tabular_f4a_fb` (v_10_3, family-balanced, same grid as v_10_1). They are in `models/ensemble/ensemble_v7_f4a.json` and were scored in `data/models/v7/ensemble/ensemble_e_6_1.log`, with stacker weights 0.4681 and 0.3849. This closes W1 item 4 and the CHECK at Paper.md:685. Because of it, e_6_1b would be identical to e_6_1.
- **The approximate as-of node table still carries tip information.** `recv_share` is identical to the tip value for 100% of nodes. `lograte` differs for only 1.8–3.5% of nodes. The as-of `logd` equals tip rate × as-of age, so the tip rate can be recovered exactly from `logd` and `loglife`. So "rate unchanged by construction, receive share cannot be adjusted" is true, but mean-replacing those two columns does not remove the tip information. That makes W2.2 a reliance check, not a validity check. The real check is W2.3.
- **The exact as-of pass is feasible with existing building blocks:**
  - the node→address mapping in `v8_node_chain` (index into the 156,820,326 `v7_chain_degree/targets.npy` hashes);
  - the block fetch in `index/block_scan._fetch_block`;
  - the worker and hash code in `chain_degree.py` / `chain_span.py`.

  The existing v7 tables hold only tip totals and tip first/last per address, so a new pass with running counters is needed. Estimate: about 3 h of disk slot (the past full passes took 1 h 58 min alone and 2× longer next to a GNN), about 12–17 GB RAM, and roughly half a day of script work. The same pass also yields exact v4a and exact v5a (v5's cs_* columns are per-role aggregates of the same per-address tx/recv/first/last).
- **The tip mirrors are not matched.** e_8_2, e_8_0 and e_8_1 include the two set-v5 tip trees; e_8_3, e_8_4 and e_8_5 do not. Only e_6_1↔e_6_0 and e_8_6↔e_8_1 are matched. Corrected table in §2.4. The three new mirrors need CPU only, since all their member scores already exist.
- **The stacker is not group-aware.** `evaluation/ensemble.py:173` uses StratifiedKFold, and the validation OOF scores are never saved. W5 has to provide a group-aware OOF harness before decision 0.1 can be applied.
- **W2 GPU budget is underestimated.** The plan says about 32 h (resume ≤5, SAGE+AE 9, as-of seeds 18). My range is about 12–60 h: base 12–15, plus a conditional GINE retrain of 7–9, plus seeds of 14–36 depending on which networks are selected. Disk slot: about 3 h.

## 2. Plan items that are wrong or infeasible

### 2.1 §5.5 W2.5 e_6_1b, and §3 W1 item 4: drop

- **Problem:** the premise "one v4a tree for two v4 trees" is false.
- **Evidence:** `models/ensemble/ensemble_v7_f4a.json` members are sage_autoencoder_f3, gine_f3, tabular_f3, tabular_f3_fb, tabular (v1), tabular_f4a and tabular_f4a_fb. `e_6_1/result.json` weights: f4a 0.4681, f4a_fb 0.3849. `hyperparams_v7_f4a_fb.json` differs from `hyperparams_v7_f4_fb.json` only in version, model_path and `feature_set` (v4 → v4a); both use family_balance power 0.25 and an 8-trial grid (`data/models/v7/tabular/v_10_{1,3}/result.json`).
- **Replacement text:** "5. ~~e_6_1b~~ — not needed: e_6_1 already replaces both v4 tree models by their v4a twins (v_10_2 plain, v_10_3 family-balanced; W2 audit). Table 13 row 'Ensemble S3 with v4a tree models instead' is correct as written." Remove the e_6_1b row from the ladder and its id from rule 1.7. Tier 1 loses this item and costs nothing.

### 2.2 §5.2 W2.2 validity check: the mean-replace test cannot show validity

What `data/models/v8/build_node_chain_asof.py:41-57` does, compared with the tip builder `build_node_chain_features.py:23-35`:

| column | tip | approximate as-of | changed nodes (3×1M-row slices) |
| --- | --- | --- | --- |
| logd | log1p(tx) | log1p(max(tx·share, 1)), share = clip((h−first+1)/(last−first+1), 0, 1) | 30.1–31.3% |
| lograte | log(tx/life) | log(tx_asof/life_asof), which equals the tip value unless the floor at 1 or first > h applies | 1.8–3.5% |
| loglife | log(last−first+1) | log(clip(h−first+1, 1, life)) | 29.0–30.1% |
| recv_share | recv/tx | recv_tip/tx_tip, the same formula | 0.0% |

68.5–69.7% of nodes are unchanged in all four columns, which matches "71%" in Paper ^x14. Log column means: tip logd 3.476 / lograte −5.601 / loglife 8.933 / recv 0.57; as-of 3.263 / −5.552 / 8.654 / 0.57 (`build_node_chain_features.log`, `build_node_chain_asof.log`).

- The statement "rate unchanged by construction, receive share cannot be adjusted" is **true**.
- **But the tip rate is also inside `logd`:** d_asof = rate_tip × life_asof. On changed nodes, log(expm1(logd)) − loglife reproduces the stored as-of lograte to a median error of 0.0019. It is within 0.05 of the **tip** lograte for 94.5% of changed nodes (checked on rows 150,000,000–151,000,000). Mean-replacing `lograte` and `recv_share` therefore leaves the tip rate available to the network. The test measures how much the network relies on those columns, not how much future information is left. For about 30% of nodes (those still active after h), every column except loglife is built from tip totals.
- The height h comes from `year_last` at day precision (`ablation_chain_asof.year_to_unix`, `features._year` = year + yday/366). h is the last block **before 00:00 UTC of the graph's last day**, i.e. up to about 144 blocks early. That is why 3,473,891 nodes (1.17% of those with statistics) were "first seen after the graph's height" (log line). They get d = 1 and life = 1.

**Can `perturb_node_chain.py` do the check as is? No.** Its problems:
- `MEANS` is hard-coded to the tip table (line 47). That is acceptable for lograte (−5.601 vs −5.552) and recv_share, but wrong for logd and loglife.
- There is no joint variant: `mean_<column>` handles one column only (lines 75-79).
- It loads `<run dir>/scores_test.npz` unconditionally (line 131). v_12_1 has none, and the queued job is "train only".
- It scores the test split only (TestGAT default directory). There is no validation option.
- The `asof` variant is meaningless for an as-of model.

**Replacement text for §5.2:** "As-of reliance check [Tier 1, ≈0.2 GPU h, after v_12_1 is scored]: patch `perturb_node_chain.py` (dev worktree; means read from the table's build log or computed; variants `mean_lograte`, `mean_recv_share`, `mean_lograte+recv_share`, `mean_logd+lograte+recv_share`; `--split valid|test`; no hard requirement on stored scores). Report it as reliance, not validity. State in ^x14 that, under the approximation, rate and receive share are tip values and the count is tip rate × age for the ≈30% of nodes active after the graph's time, and that h is the last block before the graph's last day. Validity is tested by W2.3 (re-score on the exact table)."

### 2.3 §5.3 W2.3 exact pass: feasible, but the text needs precision

- **Existing tables do not give as-of values.** `v7_chain_degree/degree.npz` holds tip tx and recv; `v7_chain_span/span.npz` holds tip first and last; `chain_asof_v1.npz` holds per-graph v4a aggregates built with the same uniform approximation (`build_chain_features.py:asof_feature_table` → `ablation_chain_asof.asof_aggregate`). None gives counts up to h, so a new pass is required.
- **What can be reused:**
  - `v8_node_chain/*.npz` `index` (int32 row into targets.npy per node, `node_chain_index.py:16`), so no GEXF re-read is needed;
  - `v7_counterparties/*.npz` (hash, role, amount, offsets; 574,326,962 rows) for v4a/v5a;
  - `chain_degree._init/_hash_of` and `index.block_scan._fetch_block` (block plus `/rest/spenttxouts`);
  - the ordered `pool.map` pattern of `chain_span.py`;
  - `node_features()` from `build_node_chain_features.py`, so exact = tip when h ≥ 975,359.
- **Design (one new script):**
  - Workers return per-block (target idx, is_recv) arrays.
  - The main process applies them block by block to the running arrays `tx`, `recv` and `last` (uint32 × 156.8M each, 1.9 GB) and keeps `first` from span.npz (0.6 GB).
  - Graphs (351,501) are sorted by exact height. When the scan passes h_g, the script gathers its node rows, writes 4 float16 values into an in-RAM table (311.9M × 4 = 2.5 GB), and aggregates its v7 counterparty rows into exact ca_*/cd_*/cs_* columns using the formulas of `asof_aggregate` / `shape_aggregate`.
  - RAM: node index 1.25 GB, v7 rows (int32 idx, uint8 role, float32 amount) about 5.2 GB, targets mmap 1.25 GB, about 10 workers. Total about 12–17 GB, which fits 30 GB **only if no GNN is training**.
- **Distinct addresses:** 156,820,326 is the counterparty set (`chain_degree_20261121_012200.log` line 1). The number of distinct addresses actually referenced by the 296.8M node rows is not verified; I did not read the 36 chunk files. It is at most 156.8M.
- **Built-in validation:**
  - at the end of the pass, the counters must equal degree.npz tx/recv and span.npz last exactly;
  - graphs whose nodes all have last ≤ h must reproduce node_chain_v1 exactly;
  - tx_asof ≤ tx_tip everywhere.
- **Heights:** W2.3 needs the exact last height per graph, not `year_last`. The cache records hold edge `timestamp` (unix s, `graph_cache.py:214`). Last height = searchsorted(maximum.accumulate(block_times), max timestamp, 'right') − 1, giving block-level precision. W1's graph_meta (rule 1.6 "first/last block") should be built this way, and W2.3 should take h from it.
- **Outputs:** the GNN can read a new node table with **no code change**: `dataset.node_chain_table` (`graph_cache.py:566,593`, `hyperparams.py:85`), new file `node_chain_asof_v2.npy` + `_index.npz`, plus a new config. Exact v4a/v5a tree members, however, **need a code change**: `models/tabular/features.py:337,345` fixes one table file per feature set and there is no config override. That means new keys such as `"v4x"` and `"v5a"`, i.e. a post-tag commit (rule 1.2).
- **Replacement text for the first sentence of §5.3:** "One block-ordered pass (blocks 0–975,359, bitcoind REST, about 3 h disk slot, never next to a GNN run) with running per-address counters (tx, recv, last; first from span.npz) over the 156.8M v7 counterparty addresses. It emits, for every graph at its exact last height (W1 graph_meta, from cache timestamps), the node statistics of its cached nodes (via `v8_node_chain` indices) and the per-role aggregates of its v7 counterparty rows. It writes `node_chain_asof_v2.npy` (same layout and index as v1), `chain_asof_v2.npz` (exact v4a, same 21 columns) and `chain_activity_asof_v1.npz` (exact v5a: 18 exact-as-of cd columns + 15 cs columns). Checks: final counters = degree/span tables; h = tip reproduces node_chain_v1."
- **Re-scoring needs separate output paths.** `ensemble.member_scores` caches `scores_{split}.npz` next to `testing.model_path` (`evaluation/ensemble.py:53`). Re-scoring v_12_1 on the exact table with the same config would collide with the approximate-table scores. Use a new config whose model_path points to a new directory (e.g. `data/models/v8/gine_asof/v_12_1x/`, with a copy of best.pt and a checksum), or give the harness a scores tag.

### 2.4 §5.7 ladder: three tip mirrors are not matched (decision 0.5 primary comparisons)

Member sets: T = {SAGE+AE f3, GINE f3, tree v1 (`tabular`), tree v3, tree v3 fb} = S2/e_4_0 (`ensemble_v5.json`).
- e_6_0 = T + v4 + v4fb
- e_6_1 = T + v4a + v4afb
- e_7_0 = e_6_0 + v5 + v5fb
- e_8_2 = e_7_0 + GINE nc
- e_8_0 = e_7_0 + GINE nc + SAGE nc
- e_8_1 = e_7_0 with the f3 GNNs replaced by the nc GNNs

So the plan's e_8_3↔e_8_2, e_8_4↔e_8_0 and e_8_5↔e_8_1 each differ by the v5 tree pair, in addition to the as-of swap. Corrected table (replacement for §5.7; "v4a" means the exact v4a if W2.3 ran, otherwise the published approximate one, labelled):

| As-of ensemble | Members (n) | Tip mirror (n) |
| --- | --- | --- |
| e_6_1 (as published) | T + v4a pair (7) | e_6_0 (7) |
| e_6_1x (if W2.3) | T + exact v4a pair (7) | e_6_0 |
| e_8_3 | e_6_1(x) + GINE as-of (8) | **new** e_6_0 + GINE nc (8) |
| e_8_4 | e_8_3 + SAGE+AE as-of (9) | **new** e_6_0 + GINE nc + SAGE nc (9) |
| e_8_5 | e_6_1(x) with the f3 GNNs replaced by both as-of GNNs (7) | **new** e_6_0 with the f3 GNNs replaced by both nc GNNs (7) |
| e_7_0a (if v5a) | e_6_1x + v5a pair (9) | e_7_0 (9) |
| e_8_6 | e_8_5 + v5a pair (9) | e_8_1 (9), already matched |

Optional, if v5a exists: e_8_3 + v5a ↔ e_8_2 and e_8_4 + v5a ↔ e_8_0, which keeps the existing mirrors. Reserve ids for the three new tip mirrors (e.g. e_8_9, e_8_10, e_8_11) and for the as-of seed ensembles (rule 1.7 reserves e_8_7/e_8_8 for tip only). All tip-mirror member scores already exist: `scores_{valid,test}.npz` in v7/tabular/v_10_0, v_10_1, v8/gine/v_12_0, v8/sage_autoencoder/v_12_0 and v5 dirs. So the mirrors cost CPU minutes, not GPU.

Rule needed: "In every as-of row, GINE/SAGE+AE as-of are scored on the exact table once it exists." Paired comparisons must use ensembles rebuilt under the same (W5) protocol on both sides. Do not pair a published stratified-OOF ensemble with a group-OOF one.

### 2.5 Decisions 0.1, 0.3 and 0.4: wording that will be ambiguous at run time

- **0.1:** "chosen only on group-aware 5-fold OOF validation AP". The current code cannot do this: folds are `StratifiedKFold(5, shuffle, 42)` (`ensemble.py:173`), OOF scores are not written to disk (only `scores_test.npz`, line 217), and the stacker for test is fit on all of validation (line 180, which is fine). **Needs W5:** StratifiedGroupKFold by component_id from graph_meta, the same folds for every candidate, valid OOF + fold ids + member logits saved, and a paired bootstrap on validation OOF.
- **0.3** with four candidates is under-specified. Proposed text: "Take the candidate with the highest OOF AP. Among all candidates whose paired-bootstrap 95% interval of (best − candidate) OOF AP contains 0, keep the one with the fewest members; on equal member count, keep the higher OOF AP." Note that e_8_5 (7 members) wins most ties.
- **0.4:** "material = validation AP difference > 0.003" does not say of what. Proposed text: "…the single-network validation AP of GINE as-of v_12_1 scored with the approximate vs the exact table. If |Δ| > 0.003, GINE as-of is retrained on the exact table (v_12_2) before any ensemble is selected; SAGE+AE as-of is trained on the exact table directly." Given §2.2 (tip rate in about 30% of nodes), a material change is likely: budget the retrain (7–9 GPU h) as expected rather than unlikely.
- **0.2** (seed means) applies to the fresh-address result too. The selected ensemble therefore needs **all** members per seed, as e_7_4/e_7_5 had (`ensemble_v7_f5_full_s43.json` uses seed-specific tree configs). `hyperparams_v7_f4a{,_fb}_s43/_s44.json` do not exist (`ls models/tabular`), nor do v5a or v4x seed configs. Trees are CPU minutes, but W2.8 must list them.

## 3. Missing files, predictions or code

1. `models/gnn/encoder/hyperparams_v8_nc_asof.json`. Does not exist (`ls models/gnn/encoder`). Copy of `hyperparams_v8_nc.json` (v_12_0) with `dataset.node_chain_table` set to the exact table, a new version (v_12_1 or v_12_2), `checkpoint_dir ./data/models/v8/sage_autoencoder_asof` and matching `testing.model_path`.
2. v_12_1 predictions: none. Only best/last.pt, history, run.json and best.json are in `data/models/v8/gine_asof/v_12_1/`. Scoring of validation and test is a GPU queue job (about 5 min; tip runs took 1.3 + 3.8 min in `pipeline_v8.log`). `cli ensemble` would score them silently on GPU if run before that (`ensemble.py:57-65`).
3. Exact pass script (new). Plus the exact heights in graph_meta (W1).
4. Feature-set keys for exact v4a/v5a in `models/tabular/features.py`, and tree configs: `hyperparams_v7_f4x{,_fb}.json`, `hyperparams_v8_f5a{,_fb}.json` and their `_s43/_s44`. Post-tag commit (rule 1.2). Record it as a deviation or create a second tag.
5. Configs for the exact-table re-scores (§2.3), with separate model_path dirs: v_12_1 GINE as-of, and the tip v_12_0 GINE/SAGE re-scored on the exact table. The latter replaces Table 13's 0.778/0.799 "tip-trained, as-of-tested" rows with exact values.
6. Ensemble configs: e_8_4, e_8_5, (e_6_1x, e_7_0a,) e_8_6, three new tip mirrors, and as-of seed ensembles. Only `ensemble_v8_nc_asof.json` (e_8_3) exists; its definition (e_6_1 + GINE as-of) is correct.
7. `perturb_node_chain.py` patch (§2.2).
8. Seed configs for as-of networks (`_s43/_s44`). Only `training.seed` changes, as in `hyperparams_v5_f3_s43.json`.

## 4. Revised time estimates

| Item | GPU h | Disk slot h | CPU h | Basis |
| --- | --- | --- | --- | --- |
| W2.1 resume v_12_1 | 2–6, expect 3.5–4.5 | – | – | Early stopping holds bad_epochs = 1 after epoch 22 (`last.pt`: epoch 22, ES best 0.8283, scheduler num_bad_epochs 1, LR still 1e-3), patience 10, so at least 9 epochs (stop after epoch 31) and at most 37 (epochs 23–59). The tip twin peaked at 35 and stopped at 45, which suggests about 20–25 more. Warm epochs 480–500 s, cold 790–1700 s (`v_12_1/history.jsonl`). Memory's "12 min/epoch" is the tip GINE (670–750 s), not this run. |
| W2.1 scoring | 0.1 | – | – | `pipeline_v8.log` |
| W2.2 reliance | 0.1–0.2 | – | 0.5 patch | about 1–4 min per variant, ×4–5, test + validation |
| W2.3 exact pass | 0.2 (re-score v_12_1, v_12_0, SAGE v_12_0) | ≈3 (2–2.5 scan + load/write/validate); 4–5 if it overlaps a GNN (don't) | 4–8 dev + tests; 0.5 era-bias report | chain_degree pass 01:22→03:20 (1 h 58 min, 137 blocks/s); chain_span tail at 68 blocks/s next to a GNN |
| GINE as-of retrain on exact (0.4) | 7–9 (likely) | – | – | GINE tip 9.1 h / 46 epochs; v_12_1 warm epochs 8.2 min |
| W2.4 SAGE+AE as-of | 8–9 | – | – | SAGE tip 7.6 h (`pipeline_v8.log` 10:18→17:56) |
| W2.5 | 0 | – | 0 | dropped |
| W2.6 v5a (+ exact v4a) trees | – | – | ≈0.5; +1 with seeds 43/44 | 8 trials × 17–30 s per model (`v_10_*/result.json`) |
| W2.7 ladder (about 10 ensembles + 3 mirrors) | 0 if members pre-scored | – | ≈0.5 | e_8_x builds took 0.2–2.3 min each |
| W2.8 as-of seeds | 14–18 (GINE only, e_8_3) or 30–36 (GINE + SAGE) | – | trees 1 | per seed: GINE 7–9 + SAGE 8–9 |
| **W2 total** | **≈12–15 base + 7–9 conditional + 14–36 seeds ≈ 33–60** (plan: ≈32) | **≈3** | ≈8–12 | |

**Queue order (replaces the W2 part of §10).** chk_v_12_1 → GINE as-of resume → score v_12_1 (val/test) + W2.2 (minutes) → 2024 GINE (a) while the pass script is written and tested → **[disk slot: exact pass]**, placed before 2024 GINE (b) if the script is ready → re-score v_12_1 / v_12_0 / SAGE v_12_0 on the exact table (15 min) → decision 0.4 → GINE as-of retrain on exact (if material; needed by every candidate, so it goes first) → SAGE+AE as-of (exact) → build the ladder and select (decision 0.1) → tip seeds (W3.1) → as-of seeds of the selected networks.

Selection must happen before the as-of seeds can be queued, so finishing the ladder early shortens the critical path. Do not run the pass next to a GNN: it shares the HDD with bitcoind's block files and the cache, and needs about 15 GB RAM. Consider pausing bitcoind's network sync during the pass (it is at about 977k and still syncing).

## 5. Dependencies

- **Needs from W1:** exact last height per graph in `runs/graph_meta.parquet` (from cache edge timestamps, block level, not `year_last`); component_id for the folds. W1 items 4, 5 and 6 are answered here (§6).
- **Needs from W5:**
  - a group-aware OOF stacker (StratifiedGroupKFold by component_id);
  - saved valid OOF scores, fold ids and member logits;
  - a paired bootstrap on validation OOF;
  - a selection procedure implementing 0.1/0.3;
  - a scores-path override so re-scores on another node table do not overwrite `scores_{split}.npz`;
  - seed-mean ensembles;
  - GPU scoring of v_12_1 and the exact re-scores as queue jobs.
- **Needs from infra (§2):** a disk-heavy slot; bitcoind REST serving blocks ≤ 975,359; a post-tag commit or second tag for the exact v4a/v5a feature-set code and for the perturb patch.
- **Provides to W5/W4:**
  - as-of member scores and ladder results;
  - the fresh-address result (for W4.4 Table 16, W5.6 calibration, figures);
  - exact as-of tables for the W5.5 era probe (tip vs as-of) and for W5.4 forward-in-time (exact v4a as the non-leaky tree set);
  - the approximation bias by era (Paper ^x14/^x15).
- **Provides to W3:** the selected as-of networks for seeds. W3's e_8_7/e_8_8 are the tip side of the fresh-vs-retrospective seed comparison.

## 6. Answers already established

- **W1 item 4 / CHECK Paper.md:685:** e_6_1 swaps **both** v4 trees for v4a twins, v_10_2 (plain) and v_10_3 (family-balanced, same 8-point grid). Evidence: `ensemble_v7_f4a.json`, `ensemble_e_6_1.log`, `e_6_1/result.json` (weights sage f3 0.026, gine f3 0.286, tree v3 −0.096, tree v3 fb −0.157, tree v1 0.037, v4a 0.468, v4a fb 0.385; test AP 0.8356, AUC 0.9463, threshold 0.6709). Sentence to paste: "e_6_1 replaces both v4 tree models (plain and family-balanced) by the same models trained on set v4a."
- **W1 item 5:** §2.2 table. Under the approximation, recv_share is identical to the tip value (formula plus 0 changed in 2.8M checked nodes). lograte equals the tip value except at the floor (1.8–3.5% of nodes). logd = log1p(tip rate × as-of age) and loglife = as-of age, each changed for about 30% of nodes. 68.5–69.7% of nodes are unchanged overall. The mean logd drop of 0.213 matches ^x14 "0.21". h is the last block before 00:00 UTC of the graph's last day (day precision), and 1.17% of nodes are first seen after h.
- **W1 item 6:** v5 = v4 cd_* (18) + cs_* (15): per role (sender, receiver, co_output) mean/max lograte, mean loglife, mean recv_share and unspent_frac (recv == tx), aggregated over **v7_counterparties rows** (not the node table) from tip tx/recv/first/last (`ablation_chain_shape.py:36-98`, `features.py:343-346`). These are the same per-address statistics, so an exact v5a can be built in the W2.3 pass. Under the uniform approximation, a "v5a" would be almost identical to v5 (rate and receive share unchanged), so only the exact pass gives a meaningful v5a.
- **§2.2 "epoch 23 … reproduces 0.828":** `last.pt` holds epoch index 22 (the 23rd epoch, val AP 0.8217). `best.pt` is epoch 21 (0.8283). The queued check compares best.pt against 0.8283, which is correct. `last.pt` holds the model, optimizer, scheduler (mode max on val AP), best_checkpoint, early_stopping and torch+cuda RNG. Batch order is seeded per epoch (`graph_cache.py:657`), so resuming is deterministic. Model state has 182,789 tensor elements, buffers included (not a parameter count).
- **Queued resume command:** frozen `cli.py` with cwd = main repo (`queue_runner.py:165`), so the relative `./data/models/v8/gine_asof` resolves to the main repo's run dir (correct, it continues the existing run).
- **Paper ^x15 / Table 13** "v4a keeps about two thirds of the gain": v4a uses the same day-precision h and tip-count × share approximation (`ablation_chain_asof.py:72-101`), so the hedge already in ^x15 is warranted.

## 7. Questions only the author can answer

1. **As-of time.** It is the graph's last transaction, i.e. the end of the target's observed activity (up to the 1,000-transaction cap). Is that the "fresh address" scenario intended, or should a fresh address be judged earlier (e.g. at its first or n-th transaction)? An earlier time changes the graph itself, which is out of scope for this run.
2. **If W2.3 is cut:** may the headline still be called "fresh-address" when rate and receive share of about 30% of nodes are tip values? Or should it become "approximately as-of", with ^x16 kept as an upper bound?
3. **Post-tag code:** exact v4a/v5a trees need a post-tag code change in `models/tabular/features.py`. Accept a second frozen tag (e.g. `paper-run-2026-12-w2`)?
4. **Seed means for the fresh-address result (decision 0.2):** retrain all tree members per seed (v4a/v5a s43/s44, as e_7_4/e_7_5 did), or only the networks?
5. **bitcoind sync:** may bitcoind's network sync be paused during the about-3 h disk slot?
