# Cross-review: W5 on W1 (`reports/xval/W1_findings.md`)

Read-only. Every check below ran on CPU from repo-local files; on /mnt/mydrive only the stats already taken in W5.

## 1. Claims checked

| W1 claim | Verdict | Evidence |
| --- | --- | --- |
| Conti adds zero labels (all 75 payment addresses already in Ransomwhere) | **Agree** | `build_label_table` keeps only `c == "ransom_payment"` Conti rows (index/external_labels.py:314-315); 75/75 rows of expanded_conti_addresses.csv are in ransomwhere.json with family `Conti`; only 3 of the 666 leak addresses are in Ransomwhere. Licence file = CC BY 4.0. My W5 count of 13 test / 10 validation graphs from the Conti CSVs comes from other sources (ransomwhereConti / ransomwhereUnlabeled / realcatsRansomware), so it fits. W1 and W5 agree: drop Conti from LOSO; at most an exclusion-only row. |
| Loss = Σ w·nll / Σ w, not 1/B | **Agree** | `torch.nn.NLLLoss(weight=class_weights)`, default mean reduction (models/gnn/gat/train_gat.py:233); family-balanced path divides by Σ w·s (train_gat.py:303-304); w_c = N/(2·N_c) (:228-231). |
| "1.5 hops" pilot = same graphs + per-node chain context, not a larger graph | **Agree** | index/pilot.py:6-13 (hop15 adds only node attributes; hop2 adds second-hop transactions). Paper Table 14 row ("two larger variants at three times the size") is wrong for hop15. **Missed implication:** hop15 is an early per-node chain-context result that did *not* help (0.686 vs 0.701, D2 pilot). It must be named next to contribution 7 / §9.2, which present per-node chain statistics as the key gain. Add it to the §8.2 claim re-check list. |
| Hub AP 0.8396 / 0.8391 | **Agree** | ablation_counterparty.json `hub`: valid 0.8368, test 0.8396; hub_leak_check.json `all`: valid 0.8396, test 0.8391; train-only 0.7555. Two runs. Paper "0.84" is fine; state which run. |
| Parameter counts 182,789 / 221,222; LayerNorm in GINE MLP | **Agree; wrong line citation** | train logs: "GraphGINE: 182789 parameters", "GraphSAGEWithAutoencoder: 221222". The MLP is Linear → **LayerNorm** → ReLU → Linear, train_eps=True at models/gnn/gine/model.py:24-25. The file has 28 lines, so W1's ":131-133" is wrong; fix it before it reaches w1_facts.json. LayerNorm and BatchNorm both have 256 affine parameters, so the reviewer's count matched for the wrong reason. Also confirmed: Table 8 weight decay 1e-4 (hyperparams_v8_nc.json; the code default is 5e-4). |
| 55,077 anomaly graphs (15.7%) | **Agree** (found independently) | split_report.json families: 42,031 / 6,684 / 6,362; v_11_0 training log "train 263219 (42031 anomalies)". Whites 296,424, not 300,424. |
| e_6_1 two-for-two → drop e_6_1b; stacker weights, τ, τ_r; validCV ranking e_8_0 > e_8_2 ≈ e_8_1 | **Agree** (bit-exact refit in W5) | W5 gate recomputation: same coefficients, τ 0.651134 / τ_r 0.115484; validCV 0.86644 / 0.86512 / 0.86511. |
| Gate must use the original StratifiedKFold(rs=42) folds; group folds are a new analysis | **Agree** | Same conclusion as W5 §2.1. Minor: the fold code is at ensemble.py:172-181, not :166-172. |
| Figure 7 grid; no bootstrap code anywhere | **Agree** | report/paper_notes_data.py:69; grep finds no bootstrap code. |

No disagreement on numbers. Corrections: the two line citations above, plus one nuance under "component_id" (§2).

## 2. Does the planned graph_meta.parquet give the harness every column it needs?

| Harness need | W1 plan (§6.7) | Adequate? / cost / fix |
| --- | --- | --- |
| Years for validation (and train) | `year_first/med/last` from cache_v4 `tabular_v1.pkl` | **Yes.** One 399 MB read in a disk slot, minutes. Keys are (stem, size, mtime[, prune digest]), so join on the stem. For pruned train graphs these are the pruned-record years, which is right for forward-in-time. Also store `year = floor(year_med)`: the paper's recall-by-year uses it (it reproduces 2,109 anomalies in 2016–17). |
| Test years order | "v7/test_year_med.npy" | **Caveat W1 omits:** the file has no names. W5 verified that it is in member-score order (it reproduces the stored era-neutral AP of 6 ensembles exactly). graph_meta must take years by name from tabular_v1.pkl and use the npy only as a cross-check. |
| Group ids for OOF folds | component_id (valid, test, global) by union-find over index.pkl transaction keys | **Yes for valid/test**: 378 MB read, minutes. **Fix "global":** index.pkl holds *unpruned* keys for train graphs. A global union-find would join train graphs to valid/test graphs through exactly the transactions the split pruned. Compute components on the kept transactions (unpruned keys minus prune.pkl for train), or per split only. OOF folds need only components *within validation*. W1's "first computation: component-size distribution" is the right gate for whether Louvain must replace components. |
| Louvain ids (cluster-bootstrap sensitivity) | test/valid-only Louvain (cheap) or exact rerun of `_louvain_groups` (~1–2 h, needs the 4,801 excluded GEXFs) | **Adequate.** Label test-only Louvain as "Louvain of the test set", not "split groups". The exact rerun is optional. Verify it by reproducing 263,219 / 44,482 / 43,800 / 4,801. |
| Era weights | store `year_bin`, compute weights per evaluated subset | **Agree.** Better than a stored weight column; rule 1.6 should be amended to say so. |
| No-overlap for validation | v7_counterparties pass, ~0.2 h disk slot | **Feasible, not blocking.** Rule 1.9 needs no-overlap on test only (stored, 7,963). The rows are pruning-aware (extract_counterparties.py:3-4, 93-99), so reuse `shared_with_train` (validate_degree_model.py:57-71) with the `valid_` chunk prefix to keep the definition identical. Chunk size is unmeasured (est. ~12 GB); make it a 0.3–0.5 h disk slot, not 0.2. |
| white_kind | hard_whites_v3.json, else block-sampled | **Yes.** Local, seconds. Rounds of block-sampled whites need the scan* dirs: optional, not needed by the harness. |
| Source by precedence (+ membership) | label prefix; joins to raw tables | **Yes.** The Real-CATS exclusion row needs both anomalies (prefix `realcats`) and benign whites (hard_whites `source: realcats`, 7,737 test). Include a `source` value for whites too. |
| Target exposure | address hash of test stem ∈ train counterparty hashes, same pass | **Yes.** Same slot as validation no-overlap. |
| Labels for train graphs | index.pkl meta["label"] | **Yes.** Cross-check per-family counts against split_report.json. |
| graph_id universe | v7/chain_shape_features.npz `stems` | Verified: 351,501 unique stems. |

Cost of the harness-relevant columns: ≈ 0.5–1 CPU-h and ≈ 0.5–1 h of disk slot (the two pickle reads plus one counterparty pass). That is about W1's 3–4 CPU-h total, minus the optional items. The exact Louvain rerun and exact first/last blocks are not needed by the harness.

## 3. What W1 missed that affects the harness

1. **Hidden HDD reads in the evaluation path.** `run_ensemble` calls `split_years`, which builds `cached_dataset` (stats every test GEXF) and loads tabular_v1.pkl unless `"time_matched": false` (ensemble.py:183, 137-149). summarize_v8.py:65 and perturb_node_chain.py:125 do the same. `member_scores` silently re-scores through the cache when an npz is missing (ensemble.py:52-82). W1 lists the gate inputs but not these traps. The harness and all W2/W3 ensemble runs must take years from graph_meta and fail on a missing npz.
2. **Ensemble `scores_test.npz` carries no labels and no validation OOF.** W1 notes this. The harness must join labels by name from graph_meta, never by position.
3. **Single-model rows: raw vs clipped scores.** W1 documents the 1e-6 clip. Add that single-model metrics must use raw scores: the clip makes 1,052 ties and moves GINE v_12_0 AP from 0.84724 to 0.84712. Keep the clip only inside the stacker, for gate parity.
4. **Validation component sizes are a go/no-go for rule 1.4.** Louvain refinement cut big transaction components, and the pieces can land in the same split. One validation component could hold thousands of graphs and wreck StratifiedGroupKFold balance. This must be the first number W1 hands to W5, before W2 selection (decision 0.1) depends on it.
5. **The tabular trainer is not disk-light.** This matters for W1's re-split estimate and for W4/W5 tree work. Each run stats every GEXF of the three splits (graph_cache.py:314) and reads 0.4–0.6 GB pickles per feature set from the HDD. A one-off export of feature matrices and graph_meta-keyed names (one disk slot) should precede W3.5, W4.2 and W5 §8.4.
6. Minor: "mean over nodes × 20 input dims" for the SAGE+AE reconstruction loss was not re-checked here (not verified).
