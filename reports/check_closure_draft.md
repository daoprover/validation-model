# CHECK closure (draft)

Sources checked:
- every `CHECK`, `Reviewer risk` and `==placeholder==` in `reports/paper_snapshot.md`, with line numbers in that file;
- every open item in `paper_run/Review 2026-12-05.md` and `paper_run/Review 2026-12-05 round 2.md`.

Each item gives: the answer (from `reports/w1_facts.json` [id], stored files, or the harness) → a sentence ready to paste, or **open: needs X**. Numbers are from stored files; see `reports/paper_number_diff.csv`.

## A. CHECK comments in the snapshot

| # | Snapshot line | CHECK | Answer (evidence) | Ready-to-paste text / action |
| --- | --- | --- | --- | --- |
| A1 | 234 | Conti provenance and licence; BitMEX 336,000 source; Real-CATS licence | Conti adds **no** labels. All 75 payment addresses are already in Ransomwhere (family Conti). The Conti repository is CC BY 4.0. [9e, x1] BitMEX 336,000 = the tag-pack size (335,932 available, 3,000 kept). [x2] Real-CATS: no licence stated. | Table 3: drop "Conti payments [@gray2022conti]" from the row. ^d5: "…(BitMEX alone appears with 335,932 addresses in one GraphSense tag pack)." Real-CATS: **open: author decision** (gate §11). |
| A2 | 239 | Exact unique anomaly address count (~178,000) | 178,325 unique anomaly addresses: BitcoinHeist 20,848 + Ransomwhere 4,565 not in BitcoinHeist + extra_labels_v2 27,994 + extra_labels_v3 124,918, with 0 pairwise overlap. [9b] | ^d6: "This is why 178,325 unique labelled anomaly addresses become 55,077 anomaly graphs." Table 3: BitcoinHeist "20,848 anomalies". |
| A3 | 253 | 100-counterparty cap | Seeded random sample, applied at caching time. Rule: for each transaction node with more than 100 address neighbours (inputs and outputs together), sample with Random("42:{address}"). The target is always kept and counts within the 100. Transaction nodes are never removed. The graph-level chain features use the uncapped counterparties. [7] | ^d8: "A transaction with more than 100 counterparties keeps a seeded random sample of 100 of them, always including the target address; the graph-level features of Section 6.1 use all counterparties." |
| A4 | 293 | Louvain weights, resolution, seed; size bins; assignment; excluded graphs | Bipartite graph of graphs and shared transactions, unweighted; networkx Louvain, seed 42, resolution 1. Groups larger than 100 graphs are re-split with resolution doubling from 1 to 64. Groups are assigned largest first to the part with the lowest relative fill over families and 7 file-size buckets (log₄ bins, < 16 KiB … ≥ 16 MiB). Targets 0.70 / 0.15 / 0.15; realised 74.9 / 12.7 / 12.5%. Validation–test conflicts are moved to train. **4,801** training graphs lost every transaction to pruning and were excluded. [12b, 9a] | Appendix (draft in `reports/appendix_draft.md`). ^d14 add: "Training graphs left without any transaction after pruning (4,801) were excluded; the remaining 351,501 graphs form the dataset." |
| A5 | 307 | "Every test family also appears in train" for split_v4 | Yes for validation and test (0 unseen families). [10a] | ^d15 add: "Every family of the validation and test sets also occurs in training." |
| A6 | 362 | Table 7 definitions, log base, multiplicity, co-inputs in v4/v5 | Set totals confirmed from `len(feature_columns)`: 34 / 65 / 82 / 100 / 115 / 103. Natural logs. One row per distinct counterparty and role, uncapped, honouring the pruning. **Co-inputs are not used in v4 / v4a / v5** (senders, receivers, co-recipients only). "Time to empty" = `drain_lag_log` in v3. [6, 12h] | Table 7 v3 row: add "time to empty". Caption: "Logs are natural; each distinct counterparty counts once per role; co-inputs enter set v2 only." Appendix lists every column (`appendix_draft.md`). Group sizes inside rows: open, check against the appendix list. |
| A7 | 413 | Parameter counts | GINE 182,789; SAGE+AE 221,222 (training logs). The report's 179,973 / 217,761 are the f2 networks. [2a] | ^m10b: "The network has 182,789 parameters." ^m11c: "…221,222 parameters." |
| A8 | 415 | ReLU inside the sum; activation inside the MLP | Yes, ReLU(h_u + W_e e_uv) inside the sum. The MLP is Linear → **LayerNorm** → ReLU → Linear (not BatchNorm). ε is trainable. [2b] | ^m10: "…through a two-layer MLP of width 128 with layer normalisation and ReLU between its layers." Remove the CHECK. |
| A9 | 439 | Width of W_g | 128: Linear(82, 128) → LayerNorm → ReLU. Head: Linear(512, 128) → LN → ReLU → Dropout → Linear(128, 2). [2c] | Remove the CHECK. Optionally add "($W_g \in \mathbb{R}^{128\times 82}$)". |
| A10 | 457 | Class weights; reconstruction mean | w_c = N / (2 N_c) on training counts (anomaly 3.131, white 0.595). The NLL is divided by Σ w_{y_i}, **not by B**. Reconstruction = mean squared error over the batch's nodes × 20 input dimensions; λ = 0.1. [2d] | ^m9e: $\mathcal{L} = \frac{\sum_{i} w_{y_i}(-\log\hat y_{i,y_i})}{\sum_i w_{y_i}} + \lambda\,\frac{1}{\lvert V_B\rvert D}\sum_{v}\lVert\tilde x_v-\hat x_v\rVert_2^2$, "with $w_c = N/(2N_c)$ from the training class counts and $D = 20$." |
| A11 | 510 | Validation AP for the test-guided selections | Stored stratified OOF validation AP: e_8_0 0.8664 > e_8_2 0.8651 ≈ e_8_1 0.8651; e_7_6 0.8516 > e_7_0 0.8514; e_6_5 0.8452 > e_6_0 0.8449; e_4_0 0.8270 ≈ e_4_3 0.8270. [3c] Validation alone would pick e_8_0, e_7_6 and e_6_5; all differences are ≤ 0.0013. | **Open: group-OOF + cluster bootstrap (harness ready; selection rule C28).** Draft sentence: "On out-of-fold validation the candidate ensembles differ by at most 0.0013 AP; under the pre-registered rule (equivalent candidates → fewer members) the published choices are kept / [changed]." |
| A12 | 552 | Cluster bootstrap | Harness implemented (C14). Louvain groups are the primary cluster unit (largest within-split component: 16.1% of test). | First run (legacy protocol, 1,000 shared draws, seed 20261205, runs/graph_meta.npz):
- e_8_1 − e_7_0 AP +0.0141: iid [0.0121, 0.0161]; Louvain groups [0.0116, 0.0166] (32,068 groups, effective number 5,352); components [0.0102, 0.0177] ("dominated by one cluster": largest 16.1%, effective number 38.5).
- e_8_1 AP: iid [0.855, 0.869]; Louvain [0.846, 0.876]; components [0.835, 0.888].
- e_8_1 − e_8_0: Louvain [0.0001, 0.0015]; components [−0.0001, 0.0015].

Paste for ^x4: "…its AP is 0.014 higher (95% interval 0.012–0.017 under a cluster bootstrap over transaction-sharing groups; 0.012–0.016 resampling graphs independently)." **Final intervals for every comparison: Results report.** |
| A13 | 586 | e_8_1 weights; which v5 model gets 0.37 | Plain v5 tree (v_11_0) 0.3726, GINE 0.2952, SAGE+AE 0.1764, v5 balanced 0.0991; v3 trees negative (−0.107 / −0.038). [3a] | ^x2b: "…the largest weights go to the plain tree model on set v5 (0.37), GINE (0.30) and SAGE+AE (0.18); the weights scale member logits and are not importance shares." |
| A14 | 696 | e_6_1 members | Two for two: v4a plain (v_10_2) and v4a balanced (v_10_3) replace both v4 trees. [4] | Table 13 row: "Ensemble S3 with both v4 tree models replaced by their v4a twins". Also note that the row's era-neutral 0.807 belongs to the ablation run (v_10_2 has 0.809); see claims #28. |
| A15 | 703 | D1 strong balancing: which split chose the epoch | Validation (split_all/valid, 17,411 graphs), by val_macro_family_ap. [8] | Remove the CHECK. Table 14 row: "(epoch chosen by validation macro family AP)". |
| A16 | 705 | "1.5 hops"; hub count 0.839 / 0.840 | hop15 = the same D2 graphs plus per-node whole-chain context (count, lifetime, hub flag, known flag), AP 0.686. hop2 adds second-hop transactions, AP 0.707. Hub counts: two runs, 0.8396 and 0.8391. [11a, 11b] | Table 14 pilot row: "Larger or richer graphs (pilot on 17,250 graphs, D2): our graph 0.701; with whole-chain statistics on every counterparty 0.686; with second-hop transactions 0.707 at three times the size". Hub row: keep "0.84 (two runs: 0.839, 0.840)". |
| A17 | 752 | Layer comparison only on D2 | Not answerable from stored files; W4.6 (Tier 3, GPU). | **Open: needs W4.6.** Keep "on D2" in the text. |

## B. Placeholders (==…==) in the snapshot

| # | Line | Placeholder | Answer | Text / action |
| --- | --- | --- | --- | --- |
| B1 | 148 | Ransomwhere count (Table 1) | Version used: 11,178 Bitcoin addresses, newest record 2024-10-27. 10,454 is Cable et al.'s older count. [9c] | Table 1: "11,178 addresses (export of 27 Oct 2024)". |
| B2 | 219, 221, 232 | Real-CATS licence; "(decide)" | No licence stated (data/external/realcats/LICENSE to be read by the author). | **Open: author gate.** Evidence for the decision: Real-CATS supplies 3,283 of 6,362 test anomalies and 7,737 test whites. "Test without Real-CATS" metrics are computable now (harness, graph_meta `source`). |
| B3 | 295–300 | Table 4 mock | Train 263,219 / 42,031 (16.0%); validation 44,482 / 6,684 (15.0%); test 43,800 / 6,362 (14.5%); total 351,501 / 55,077 (15.7%). [9a] | Replace the rows. ^d1: "351,501 address graphs: 296,424 white and 55,077 anomaly (15.7%)". ^q2: "…15.7% of our graphs (14.5% of the test set)". |
| B4 | 638 | S5 seed row ("one seed") | Pending W3 (seeds 43 / 44 of v_12_0; e_8_1_s43 / _s44). | **Open: needs new runs (W3.1).** |
| B5 | 687–688 | GINE as-of and e_8_3 rows | v_12_1 still training; e_8_3 config exists (ensemble_v8_nc_asof.json). | **Open: needs W2 runs.** |
| B6 | 819, 823 | Ethics release decision; data and code availability | Code: tag `paper-baseline-2026-12` (531a763) exists. | **Open: author gate (release).** Draft: "Code: repository tag paper-baseline-2026-12 (commit 531a763) and the run tags paper-run-2026-12-wN." |
| B7 | 24 (abstract), 694, 807 | "update with e_8_3" | Pending W2. | **Open.** |

## C. Review 2026-12-05 (round 1) "Needs your input"

| Item | Status | Text |
| --- | --- | --- |
| Parameter counts | closed (A7) | — |
| GINE MLP BatchNorm?; W_g 128? | closed (A8, A9): LayerNorm, 128 | — |
| Class weights; NLL normalisation | closed (A10) | — |
| e_8_1 stacker weights | closed (A13) | — |
| 100-counterparty cap | closed (A3) | — |
| Exact unique anomaly count | closed (A2): 178,325 | — |
| Every test family in train | closed (A5) | — |
| Conti provenance and licence; BitcoinHeist licence | Conti closed (A1: drop the row, no labels). BitcoinHeist CC BY 4.0 per the paper's own check. | — |
| Pham and Lee | closed in round 2 | — |
| "1.5 hops" | closed (A16) | — |
| Hub count | closed (A16) | — |
| Reproducibility appendix | mostly answered: white sampling [12a], Louvain [12b], era weights [12c], tree grid [12d], families [12e], FAR grid [12f], features [12h]; draft `reports/appendix_draft.md` | Era-neutral sentence for §7: "Each graph's year is the fractional year of its median transaction time; whites are reweighted so that their share in each year bin (2009–2012, 2013, …, 2022, 2023–2026) equals the anomalies' share." |
| Ethics: what to release | **open** (author gate) | — |
| Commit the code | done: tag paper-baseline-2026-12 | Data and code availability: see B6 |

Target-exposure follow-up (^l5, "not repeated for D4"): graph_meta finds 0 of 43,800 test and 0 of 44,482 validation targets inside a training graph. This holds by construction: every transaction of an evaluation target is in its own graph, so it is pruned from any training graph that shared it.

Paste for ^l5: "On the final split no test target occurs in any training graph, since the transactions it shares are pruned from the training graphs (D3: 19% of test targets were exposed, with ROC AUC 0.938 against 0.937)."

## D. Review 2026-12-05 round 2: new CHECK items

| Item | Answer | Text |
| --- | --- | --- |
| e_6_1 members | two-for-two (A14) | see A14 |
| D1 strong balancing epoch split | validation (A15) | see A15 |
| Real-CATS licence | **open: author** (B2) | — |
| Ransomwhere count for the version used | 11,178 (B1) | see B1 |
| Miner whites: origin; pool and coinbase exclusion | 7,679 = GraphSense tag packs miners.yaml 7,461, miners_additional 203, walletexplorer 15 (capped at 3,000 per entity): deliberate service-related whites. Block sampling skips only the coinbase transaction; there is **no** mining-pool detection. [9d] | ^d5: "Coinbase transactions are never sampled as white; addresses of known mining pools enter only as labelled service-related whites." Also ^d5 conflict rule [9f]: "An address labelled both white and anomaly keeps the label it received first; the final tables contain no address with both labels." |

## E. Items still open (who or what closes each)

| Item | What closes it |
| --- | --- |
| Real-CATS licence | author gate |
| Data release / ethics | author gate |
| e_8_3 and the as-of rows | W2 runs |
| S5 seed row | W3 seed runs |
| Validation-evidence sentence (A11) | harness group-OOF selection run |
| Cluster intervals for every comparison | harness on the final set of models |
| Layer comparison on D4 | W4.6 (Tier 3) |
| ^x14 71% / −0.21 | one CPU pass over the node tables in a disk slot |
| Era-balanced training row | author names the run, or the row is dropped |
| Other-combiners range 0.8612–0.8620 | re-run from stored member logits (CPU, minutes) |
| Block-sampled white address counts (88,904 / 112,541 / 201,445) | read the scan white lists in a disk slot |
