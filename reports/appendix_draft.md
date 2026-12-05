# Appendix draft: reproducibility material (W1, plan v1 §3 item 12)

Generated 2026-12-05 from the code at tag `paper-baseline-2026-12` (531a763) and the stored run outputs. Every
statement cites the code. Numbers in tables A.6–A.8 come from `split_report.json` and the stored `result.json` /
`stacker.pkl` files (script: W1 scratchpad `appendix_data.py`; facts with evidence: `reports/w1_facts.json`).
Not answerable from the code (author/web): licences of Real-CATS, BitcoinHeist and BABD-13 wording, data release.

## A.1 Address graph and inputs

- **Graph** (`dataset/graph_cache.py:169-235`): nodes = the target address, every transaction that spends from or pays
  to it, and every input/output address of those transactions. Edges: input address → transaction, transaction →
  output address. Addresses with more than 1,000 transactions get no graph.
- **100-counterparty cap** (`graph_cache.py:134-166`), applied when the cache is built, not in the GEXF: for each
  transaction with more than 100 distinct address neighbours (inputs and outputs together), a random sample is drawn with
  `random.Random(f"{seed}:{target address}")`, seed 42. The target always stays and counts within the 100. Transaction
  nodes are never removed.
- **Node features, 12 dimensions** (`graph_cache.py:66-72`, `utils/features.py:62-64`):
  - 5 aggregates in signed log1p: sent, received, number of transactions, fees, average value;
  - is-transaction flag and is-target flag;
  - the 4 chain statistics of A.4 (zeros on transaction nodes, on the target and on unknown addresses);
  - a known-statistics flag.
- **Edge features, 8 dimensions:** amount, fee and size in signed log1p; time of day one-hot (4 bins of 6 h, UTC); a
  reverse-direction flag (edge_direction "both").

## A.2 Graph-level feature sets (`models/tabular/features.py`)

- **Set v1, 34 columns** (`record_features`, :68-123): computed on the cached (capped) record.
  - Size: nodes, edges, transactions, addresses, addresses per transaction.
  - Target node aggregates; balance (log and zero flag); spend and receive degree.
  - Transaction fee and output statistics; input/output counts.
  - Edge amount and size; received-amount mean, max and round share (multiples of 100,000 sat).
  - Neighbours' mean transaction count and multi-use share; night share (00–06 UTC).
  - Calendar columns (`year_*`, `span_days`, `hold_days`, `frac_after_2019`, `weekday_frac`) are computed but **excluded**
    from every model (`TIME`, used only for era metrics).
- **Set v2, +31 columns** (`record_features_v2`, :138-224):
  - Wallet: co-inputs of the target's spends (common-input heuristic).
  - Counterparties: senders and receivers, repeats, their transaction counts; change reuse.
  - Timing: gaps between the target's own transactions (median, mean, CV), bursts (< 1 h), active days; hold time.
  - Amounts: repeated amounts, dust (< 10,000 sat), CV, round sent amounts.
  - Shape: two-output, batch (> 10 outputs) and multi-input spends; edges per node; maximum transaction degree.
- **Set v3, +17 columns** (`record_features_v3`, :236-320):
  - Paying transactions: batch / two-output / payer inputs / fresh payers (≤ 2 transactions).
  - Received amounts: median and IQR of log amounts, top share, Gini, first-day share.
  - Cash-out: spend latency after the latest receive (median log hours, share ≤ 1 h); sweeps (1 output); peel chains
    (one of two outputs ≥ 90% of value); fresh destinations.
  - Receive/spend ratio and hour-of-day entropy.
  - **"Time to empty"** = `drain_lag_log` = log1p(days from the last receive to the last spend).
- **Sets v4, v4a, v5** (chain features, `features.py:326-345`).
  - Source: one row per distinct counterparty and role per graph, extracted from the GEXF (uncapped), skipping
    transactions pruned by split_v4 (`data/models/v7/extract_counterparties.py:1-14`).
  - **Roles used: sender, receiver, co-output. Co-inputs are not used** (`ablation_chain_degree.py:31`).
  - Multiplicity: each distinct counterparty counts once per role. Amounts are summed only for the value-weighted share.
  - **v4, cd_\*** (tip degree d = transactions up to block 975,359), per role:
    - log1p(number of counterparties);
    - mean and max of log1p(d);
    - service share (d ≥ 1,000);
    - amount-weighted service share;
    - one-shot share (d ≤ 2).
  - **v4a, ca_\***: the same statistics on the as-of degree of A.5, plus mean log age.
  - **v5, cs_\*** (v4 plus, per role): mean and max log(d / lifetime), mean log lifetime, mean receive share, unspent
    share (receives == d) (`ablation_chain_shape.py:36-91`).
- All logs are natural. The networks receive set v3 as their graph-level input, as signed log1p with NaN → 0
  (`features.py:126-133`).

## A.3 Networks and training

- **Shared body** (`models/gnn/base.py`):
  - input Linear(12→128);
  - 3 residual blocks x ← x + Dropout₀.₃(ELU(LayerNorm(conv(x))));
  - readout = mean pool, max pool and the target node's embedding;
  - graph-level input W_g = Linear(82→128) → LayerNorm → ReLU;
  - head Linear(512→128) → LayerNorm → ReLU → Dropout₀.₃ → Linear(128→2) → log_softmax.
- **GINE** (`models/gnn/gine/model.py:24-25`): GINEConv with MLP Linear(128,128) → **LayerNorm** → ReLU → Linear(128,128).
  ε is trainable. The 8 edge features are projected to 128 and added to x_j inside a ReLU, then summed:
  out = MLP((1+ε)x_i + Σ_j ReLU(x_j + W_e e_ji)). 182,789 parameters.
- **SAGE+AE** (`models/gnn/encoder/model.py`): the node input (12 node + 8 mean incoming edge features = 20) goes through
  an autoencoder 20→128→128→16→128→128→20 (ReLU, dropout 0.2). The 16-dim code feeds Linear(16→128) and three
  SAGEConv(mean) layers. 221,222 parameters.
- **Loss** (`models/gnn/gat/train_gat.py:227-234, 300-308`):
  - L = Σ_i w_{y_i}(−log p_{i,y_i}) / Σ_i w_{y_i} + λ·MSE(x̂, x);
  - w_c = N/(2N_c) on the training split (anomaly 3.131, white 0.595);
  - λ = 0.1 for SAGE+AE only; the MSE is the mean over the nodes of the batch × 20 dimensions.
- **Training:**
  - AdamW, lr 1e-3, weight decay 1e-4, gradient clip 1.0; ReduceLROnPlateau(0.5, patience 3, min 1e-5) on validation AP;
  - batches of 64 graphs and ≤ 150,000 nodes (node-budget sampler, seeded per epoch);
  - ≤ 60 epochs, early stop after 10 without improvement, best epoch by validation AP;
  - seed 42; `dataset.seed` stays 42 for all seeds (cache name and cap sample).
- **Tree models** (`models/tabular/train_tabular.py:24-39, 98-117`):
  - HistGradientBoostingClassifier, ≤ 2,000 iterations, early stopping on 10% of train (patience 50);
  - class-balanced sample weights;
  - family-balanced twins multiply anomaly weights by n_f^−0.25, rescaled so the mean over anomalies is 1
    (`evaluation/families.py:96-116`);
  - grid of 4 settings for set v1 and 8 otherwise (A.7), chosen by validation AP.
- **Stacker** (`evaluation/ensemble.py:165-181`):
  - logistic regression (C = 1, lbfgs) on member logits logit(clip(p, 1e-6, 1−1e-6)), fitted on all validation graphs;
  - τ maximises F0.5 on 5-fold *stratified* out-of-fold validation predictions (shuffle, random_state 42);
  - τ_r = the highest threshold with OOF recall ≥ 0.9, capped at τ.

## A.4 Chain statistics per node (`data/models/v8/build_node_chain_features.py:27-38`)

For each address node (not the target) with tip count d, receive count r, first and last block f, l (all to block
975,359):
- logd = log1p(d)
- lograte = log(max(d,1) / max(l−f+1,1))
- loglife = log(max(l−f+1,1))
- recv_share = r / max(d,1)

The table is float16, in the node order of the cached (capped, pruned) record.

## A.5 As-of approximation (`data/models/v8/build_node_chain_asof.py:41-58`, `data/models/v7/ablation_chain_asof.py`)

The graph height h comes from the graph's last edge time (`year_last`, day precision) via the block header times.

| Quantity | Definition |
| --- | --- |
| share | clip((h−f+1)/(l−f+1), 0, 1) |
| d_asof | max(d·share, 1) |
| life_asof | clip(h−f+1, 1, l−f+1) |
| logd | log1p(d_asof) |
| loglife | log(life_asof) |
| lograte | log(d_asof/life_asof) |
| recv_share | unchanged |

Consequences:
- lograte equals the tip value unless the clamps act (1.7–3% of nodes); recv_share is identical (0% changed).
- About 69–71% of nodes keep all four values.
- v4a applies the same estimate to the counterparty degree and adds the age h−f+1.

## A.9 Data sampling and split

- **White sampling** (`index/block_scan.py:74-111`):
  - one block every `step` blocks per round; round parameters are in the dataset config (`extra_white_samples`,
    `provider_whites`; seeds 42–56);
  - per block: 16 non-coinbase transactions drawn with `Random("white-txs:{h}")`;
  - candidates = all their input and output addresses, minus labelled addresses;
  - 2 addresses drawn with `Random("{seed}:{h}")`.
  - The coinbase transaction is skipped. There is **no mining-pool detection**. Known miner addresses (7,679,
    GraphSense miners packs) are *service-related whites*.
- **Label precedence** (`index/external_labels.py:304-330, 531-570`):
  - order: BitcoinHeist → Ransomwhere → the v2 table (Conti payments, OFAC ransomware, GraphSense, sanctions,
    Real-CATS) → the v3 table (WatchYourBack, GraphSense v3) → service whites;
  - an address that already has a label, or is already a white sample, keeps it, and the new label is skipped;
  - Conti payments added 0 addresses (all 75 already in Ransomwhere);
  - one white entity contributes at most 3,000 addresses (`capped` in `hard_whites_v3.json`, e.g. bitmex 335,932 → 3,000).
- **Split** (`dataset/split.py:72-136, 187-290`; command `data/models/v4/run_v4.sh:45-49`):
  1. Graph: graphs plus every transaction held by more than one graph, unweighted.
  2. Communities: `networkx.louvain_communities(seed=42, resolution=1)`.
  3. Communities larger than 100 graphs are split again by Louvain on their subgraph, doubling the resolution from 1
     up to 64.
  4. Groups are shuffled (`Random(42)`) and sorted by size, largest first. Each goes to the part with the lowest
     relative fill over its families and 7 log-4 GEXF file-size buckets (<16 KiB, 16–64 KiB, …, ≥16 MiB).
     Target fractions are 0.70/0.15/0.15.
  5. Validation/test graphs that share a transaction are moved to train (greedy).
  6. Train graphs lose the transactions they share with validation/test (73,271 graphs, 703,946 transactions).
  7. Train graphs left with no transaction are excluded (4,801).

  Result: 263,219 / 44,482 / 43,800 graphs (74.9/12.7/12.5%). No group, component or Louvain id is stored.
- **Within-split transaction components** (W1, `reports/w1_components.json`):

  | Split | Largest component | Effective number of components |
  | --- | --- | --- |
  | Test | 7,045 graphs (16.1%) | 38.5 |
  | Validation | 9,245 graphs (20.8%) | 23.1 |
  | Train, on kept transactions | 100,737 graphs (38.3%) | — |

  Louvain re-run per split gives groups of at most about 100 graphs.

## A.10 Evaluation

- **Era-neutral metrics** (`evaluation/time_match.py:15-41`):
  - year = `year_med`, the fractional year (year + day-of-year/366) of the median edge timestamp;
  - bins: ≤2012, 2013, …, 2022, 2023–2026; unknown year is its own bin;
  - anomalies get weight 1;
  - whites in bin b get (anomalies in b / anomalies) / (whites in b / whites), computed on the evaluated set.
- **Families:** the raw label without its source prefix (`evaluation/families.py:18-67`). The macro family AP averages
  over the 36 families with ≥ 10 test graphs (A.6).
- **Figure 7 false-alarm rates:** 0.05%, 0.1%, 0.2%, 0.5%, 1%, 2%, 5%, 10%, 20%, 50% (`report/paper_notes_data.py:69`).
- **Bootstrap:** no code or output is stored for the published intervals. The W5 harness re-implements them:
  paired percentile bootstrap, 1,000 resamples, plus a cluster bootstrap over the units of C16.

### A.6 The 36 families with at least 10 test graphs

| Family | Category | Train | Validation | Test |
| --- | --- | --- | --- | --- |
| Cerber | ransomware | 6,426 | 1,377 | 1,378 |
| BlackmailScam | extortion | 5,068 | 889 | 833 |
| Locky | ransomware | 5,786 | 589 | 597 |
| Ransomware | ransomware_reported | 2,881 | 498 | 502 |
| Deadbolt | ransomware | 1,748 | 370 | 373 |
| InvestmentScam | scam | 2,328 | 362 | 357 |
| BitcoinTumbler | illicit_service | 1,918 | 287 | 278 |
| SextortionScam | extortion | 1,392 | 266 | 249 |
| GiveawayScam | scam | 1,069 | 214 | 209 |
| ImpersonationScam | scam | 1,037 | 195 | 189 |
| DarknetMarket | illicit_service | 1,017 | 162 | 154 |
| Trusttradingscam | scam | 764 | 128 | 122 |
| ransomwhereUnlabeled | ransomware | 505 | 108 | 108 |
| CryptXXX | ransomware | 1,071 | 151 | 95 |
| Hack | theft | 509 | 97 | 87 |
| Theft | theft | 439 | 79 | 86 |
| PhishingScam | scam | 535 | 86 | 79 |
| RomanceScam | scam | 516 | 87 | 65 |
| Clipper | theft | 550 | 40 | 59 |
| FakeReturnsScam | scam | 477 | 77 | 58 |
| SocialMediaScam | scam | 375 | 63 | 54 |
| CryptoWall | ransomware | 1,698 | 139 | 47 |
| CryptoLocker | ransomware | 1,355 | 87 | 44 |
| Terrorism | terrorism | 129 | 22 | 24 |
| OFAC | sanctions | 144 | 14 | 22 |
| AlQaedaForfeiture | terrorism | 115 | 17 | 19 |
| FakeProjectScam | scam | 105 | 21 | 19 |
| MiningScam | scam | 114 | 21 | 17 |
| Conti | ransomware | 72 | 15 | 15 |
| HydraMarket | illicit_service | 79 | 9 | 15 |
| Malware | theft | 74 | 11 | 13 |
| AdvancedFeeScam | scam | 73 | 12 | 12 |
| PonziScheme | scam | 67 | 10 | 12 |
| PigbutcheringScam | scam | 108 | 17 | 11 |
| MixingFC2021 | illicit_service | 46 | 10 | 10 |
| DonationScam | scam | 58 | 10 | 10 |

36 families; 92 families occur in test, 211 in train.

### A.7 Tree models: selected grid point per member (validation AP)

| Run | Set | Family weights | lr | leaves | L2 | min leaf | max features | iterations | valid AP | test AP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v4/v_7_0 | v1 | - | 0.1 | 31 | 1.0 | 20 | 1.0 | 1020 | 0.7586 | 0.7599 |
| v4/v_7_0_s43 | v1 | - | 0.05 | 63 | 1.0 | 20 | 1.0 | 931 | 0.7577 | 0.7614 |
| v4/v_7_0_s44 | v1 | - | 0.1 | 31 | 1.0 | 20 | 1.0 | 974 | 0.7572 | 0.7621 |
| v4/v_7_1 | v2 | - | 0.05 | 63 | 3.0 | 100 | 0.5 | 872 | 0.8049 | 0.8056 |
| v5/v_8_0 | v3 | - | 0.05 | 63 | 3.0 | 100 | 0.5 | 972 | 0.8098 | 0.8119 |
| v5/v_8_0_s43 | v3 | - | 0.05 | 63 | 3.0 | 100 | 0.5 | 892 | 0.8103 | 0.8115 |
| v5/v_8_0_s44 | v3 | - | 0.03 | 127 | 3.0 | 50 | 0.7 | 831 | 0.8093 | 0.8113 |
| v5/v_8_1 | v3 | n^-0.25 | 0.05 | 63 | 3.0 | 100 | 0.5 | 1006 | 0.8082 | 0.8108 |
| v5/v_8_1_s43 | v3 | n^-0.25 | 0.05 | 63 | 3.0 | 100 | 0.5 | 825 | 0.8069 | 0.8079 |
| v5/v_8_1_s44 | v3 | n^-0.25 | 0.05 | 63 | 3.0 | 100 | 0.5 | 965 | 0.8077 | 0.8106 |
| v6/v_9_0 | v3 | - | 0.03 | 127 | 3.0 | 50 | 0.7 | 1782 | 0.7533 | 0.7555 |
| v6/v_9_1 | v3 | n^-0.25 | 0.03 | 127 | 3.0 | 50 | 0.7 | 1970 | 0.7547 | 0.7567 |
| v6/v_9_2 | v1 | - | 0.03 | 127 | 1.0 | 20 | 1.0 | 2000 | 0.6990 | 0.7011 |
| v7/v_10_0 | v4 | - | 0.05 | 63 | 3.0 | 100 | 0.5 | 1030 | 0.8356 | 0.8380 |
| v7/v_10_0_s43 | v4 | - | 0.05 | 63 | 3.0 | 100 | 0.5 | 896 | 0.8350 | 0.8359 |
| v7/v_10_0_s44 | v4 | - | 0.05 | 63 | 3.0 | 100 | 0.5 | 999 | 0.8358 | 0.8368 |
| v7/v_10_1 | v4 | n^-0.25 | 0.05 | 63 | 3.0 | 100 | 0.5 | 903 | 0.8340 | 0.8349 |
| v7/v_10_1_s43 | v4 | n^-0.25 | 0.03 | 127 | 3.0 | 50 | 0.7 | 682 | 0.8332 | 0.8347 |
| v7/v_10_1_s44 | v4 | n^-0.25 | 0.03 | 127 | 3.0 | 50 | 0.7 | 755 | 0.8332 | 0.8349 |
| v7/v_10_2 | v4a | - | 0.05 | 63 | 3.0 | 100 | 0.5 | 991 | 0.8315 | 0.8290 |
| v7/v_10_3 | v4a | n^-0.25 | 0.05 | 63 | 3.0 | 100 | 0.5 | 906 | 0.8305 | 0.8263 |
| v7/v_11_0 | v5 | - | 0.05 | 63 | 3.0 | 100 | 0.5 | 1028 | 0.8439 | 0.8424 |
| v7/v_11_0_s43 | v5 | - | 0.03 | 127 | 1.0 | 20 | 1.0 | 766 | 0.8432 | 0.8423 |
| v7/v_11_0_s44 | v5 | - | 0.05 | 63 | 3.0 | 100 | 0.5 | 988 | 0.8434 | 0.8438 |
| v7/v_11_1 | v5 | n^-0.25 | 0.02 | 255 | 1.0 | 40 | 1.0 | 574 | 0.8398 | 0.8403 |
| v7/v_11_1_s43 | v5 | n^-0.25 | 0.05 | 63 | 3.0 | 100 | 0.5 | 798 | 0.8383 | 0.8398 |
| v7/v_11_1_s44 | v5 | n^-0.25 | 0.03 | 127 | 1.0 | 20 | 1.0 | 675 | 0.8381 | 0.8390 |

### A.8 Ensemble memberships, stacker coefficients and thresholds

| Ensemble | Members (coefficient) | Intercept | τ | τ_r | valid OOF AP | test AP |
| --- | --- | --- | --- | --- | --- | --- |
| e_3_0 | sage_autoencoder_f2 +0.2306, gine_f2 +0.2119, tabular_f2 +0.3688, tabular +0.1098 | -1.3439 | 0.6071 | - | 0.8245 | 0.8258 |
| e_4_0 | sage_autoencoder_f3 +0.0630, gine_f3 +0.3437, tabular_f3 +0.2492, tabular_f3_fb +0.1864, tabular +0.0771 | -1.2790 | 0.6754 | - | 0.8270 | 0.8248 |
| e_4_5 | sage_autoencoder_f3 +0.0630, gine_f3 +0.3437, tabular_f3 +0.2492, tabular_f3_fb +0.1864, tabular +0.0771 | -1.2790 | 0.6754 | 0.0891 | 0.8270 | 0.8248 |
| e_6_0 | sage_autoencoder_f3 +0.0025, gine_f3 +0.2918, tabular_f3 -0.1093, tabular_f3_fb -0.1649, tabular +0.0341, tabular_f4 +0.5211, tabular_f4_fb +0.3670 | -1.2858 | 0.6914 | 0.1009 | 0.8449 | 0.8426 |
| e_6_1 | sage_autoencoder_f3 +0.0261, gine_f3 +0.2861, tabular_f3 -0.0962, tabular_f3_fb -0.1565, tabular +0.0374, tabular_f4a +0.4681, tabular_f4a_fb +0.3849 | -1.2876 | 0.6709 | 0.1001 | 0.8419 | 0.8356 |
| e_7_0 | sage_autoencoder_f3 +0.0004, gine_f3 +0.2677, tabular_f3 -0.1480, tabular_f3_fb -0.1224, tabular +0.0125, tabular_f4 +0.1309, tabular_f4_fb +0.0264, tabular_f5 +0.5766, tabular_f5_fb +0.2154 | -1.2232 | 0.6517 | 0.1061 | 0.8514 | 0.8476 |
| e_8_0 | sage_autoencoder_f3 -0.1905, gine_f3 +0.1466, tabular_f3 -0.0968, tabular_f3_fb -0.0261, tabular +0.0347, tabular_f4 +0.0445, tabular_f4_fb +0.0379, tabular_f5 +0.3701, tabular_f5_fb +0.0746, sage_autoencoder_nc +0.2123, gine_nc +0.2791 | -1.2503 | 0.6697 | 0.1170 | 0.8664 | 0.8609 |
| e_8_1 | sage_autoencoder_nc +0.1764, gine_nc +0.2952, tabular_f3 -0.1068, tabular_f3_fb -0.0382, tabular +0.0374, tabular_f4 +0.0214, tabular_f4_fb +0.0458, tabular_f5 +0.3726, tabular_f5_fb +0.0991 | -1.1874 | 0.6511 | 0.1155 | 0.8651 | 0.8617 |
| e_8_2 | sage_autoencoder_f3 -0.1115, gine_f3 +0.1475, tabular_f3 -0.1072, tabular_f3_fb -0.0434, tabular +0.0292, tabular_f4 +0.0583, tabular_f4_fb +0.0438, tabular_f5 +0.3986, tabular_f5_fb +0.1069, gine_nc +0.3713 | -1.2027 | 0.6739 | 0.1158 | 0.8651 | 0.8589 |

Member names → runs: sage_autoencoder_nc / gine_nc = v8/*/v_12_0; *_f3 GNNs = v5/*/v_8_0; *_f2 GNNs = v4/*/v_7_1; tabular = v_7_0 (set v1); tabular_f2 = v_7_1 (v2); tabular_f3 / _fb = v_8_0 / v_8_1 (v3); tabular_f4 / _fb = v_10_0 / v_10_1 (v4); tabular_f4a / _fb = v_10_2 / v_10_3 (v4a); tabular_f5 / _fb = v_11_0 / v_11_1 (v5).

### A.2 Column lists

- **v1 (34)**: `n_nodes`, `n_edges`, `n_tx`, `n_addr`, `addr_per_tx`, `tgt_sent`, `tgt_received`, `tgt_ntx`, `tgt_fees`, `tgt_avgval`, `tgt_balance_log`, `tgt_balance_zero`, `tgt_spend_deg`, `tgt_recv_deg`, `tgt_spend_frac`, `coinbase_frac`, `tx_fee_mean`, `tx_fee_med`, `tx_out_mean`, `tx_out_max`, `tx_avgout_mean`, `tx_nin_mean`, `tx_nout_mean`, `tx_nin_max`, `tx_nout_max`, `edge_amount_mean`, `edge_size_mean`, `edge_size_max`, `tgt_recv_amount_mean`, `tgt_recv_amount_max`, `tgt_recv_round_frac`, `nbr_ntx_mean`, `nbr_multi_frac`, `frac_night`
- **v2 adds (31)**: `wallet_coinputs`, `wallet_multi_input_frac`, `wallet_coinput_ntx_mean`, `wallet_coinput_ntx_max`, `wallet_coinput_sent_mean`, `wallet_inputs_per_spend`, `cp_senders`, `cp_receivers`, `cp_repeat_sender_frac`, `cp_repeat_receiver_frac`, `cp_sender_ntx_mean`, `cp_receiver_ntx_mean`, `change_reuse_frac`, `span_days`, `hold_days`, `gap_median_log`, `gap_mean_log`, `gap_cv`, `burst_frac`, `active_days`, `tx_per_active_day`, `recv_count`, `recv_repeat_amount_frac`, `recv_dust_frac`, `recv_amount_cv`, `sent_round_frac`, `spend_two_output_frac`, `spend_outputs_mean`, `spend_batch_frac`, `edges_per_node`, `tx_degree_max`
- **v3 adds (17)**: `recv_from_batch_frac`, `recv_from_two_output_frac`, `recv_payer_inputs_mean`, `recv_payer_fresh_frac`, `recv_amount_med_log`, `recv_amount_iqr_log`, `recv_top_share`, `recv_gini`, `recv_first_day_share`, `spend_latency_med_log`, `fast_spend_frac`, `spend_sweep_frac`, `spend_peel_frac`, `spend_to_fresh_frac`, `recv_spend_ratio_log`, `drain_lag_log`, `hour_entropy`
- **v4 adds (18)**: `cd_sender_n`, `cd_sender_mean_logd`, `cd_sender_max_logd`, `cd_sender_service_frac`, `cd_sender_service_value`, `cd_sender_one_shot_frac`, `cd_receiver_n`, `cd_receiver_mean_logd`, `cd_receiver_max_logd`, `cd_receiver_service_frac`, `cd_receiver_service_value`, `cd_receiver_one_shot_frac`, `cd_co_output_n`, `cd_co_output_mean_logd`, `cd_co_output_max_logd`, `cd_co_output_service_frac`, `cd_co_output_service_value`, `cd_co_output_one_shot_frac`
- **v4a replaces v4's columns by (21)**: `ca_sender_n`, `ca_sender_mean_logd`, `ca_sender_max_logd`, `ca_sender_service_frac`, `ca_sender_service_value`, `ca_sender_one_shot_frac`, `ca_sender_mean_logage`, `ca_receiver_n`, `ca_receiver_mean_logd`, `ca_receiver_max_logd`, `ca_receiver_service_frac`, `ca_receiver_service_value`, `ca_receiver_one_shot_frac`, `ca_receiver_mean_logage`, `ca_co_output_n`, `ca_co_output_mean_logd`, `ca_co_output_max_logd`, `ca_co_output_service_frac`, `ca_co_output_service_value`, `ca_co_output_one_shot_frac`, `ca_co_output_mean_logage`
- **v5 adds to v4 (15)**: `cs_sender_mean_lograte`, `cs_sender_max_lograte`, `cs_sender_mean_loglife`, `cs_sender_recv_share`, `cs_sender_unspent_frac`, `cs_receiver_mean_lograte`, `cs_receiver_max_lograte`, `cs_receiver_mean_loglife`, `cs_receiver_recv_share`, `cs_receiver_unspent_frac`, `cs_co_output_mean_lograte`, `cs_co_output_max_lograte`, `cs_co_output_mean_loglife`, `cs_co_output_recv_share`, `cs_co_output_unspent_frac`
