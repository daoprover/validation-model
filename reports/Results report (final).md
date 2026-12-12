# Results report: paper re-validation run (final)

**Final, 2026-12-10; seed numbers updated 2026-12-12 with clean retrains of three tip-seed networks.** This replaces the provisional seed-42 draft (`reports/Results report.md`, 2026-12-08, kept as it was). All training and scoring of the plan is done. One author gate is still open: the **data-release decision** (section 10). Everything in this report is final except the wording that depends on that decision.

- Paper text these numbers refer to: `reports/paper_snapshot.md` (SHA-256 `e24f885d…3b48`).
- Decisions: `runs/DECISIONS.md`. Run log: `runs/RUNLOG.csv`. Step-by-step account: `reports/Work report (final).md`.
- Final harness run: `harness_final_group_oof_20261210` (code tag `paper-run-2026-12-w3c`), spec `reports/specs/final.json` (35 models, 35 pairs), output `reports/results_final_group_oof{.json,_metrics.csv,_bootstrap.csv}`.
- Clean-seed harness run (the numbers in this report wherever seeds 43/44 of e_8_1 or of the tip networks enter): `harness_final_clean_group_oof_r2_20261212` (tag `paper-run-2026-12-w3e`), spec `reports/specs/final_clean.json` (final.json with the three retrained networks), output `reports/results_final_clean_group_oof{.json,_metrics.csv,_bootstrap.csv}`.
- Seed means: `reports/seed_means_clean.json` (`report/seed_means.py`). The superseded means with the three resumed networks: `reports/seed_means.json`.

Every metric is on the 43,800 test graphs (6,362 anomalies) of split_v4, unless a row says validation.

**Seeds (decision 0.2).** Headline numbers are means ± sample SD over seeds 42/43/44 (n = 3). A seed changes network weights, dropout and batch order, and the trees' early-stopping holdout and feature subsets; data, split, cap and stacker folds stay fixed. The seed-averaged ensemble (member logits averaged over the three seeds) is a secondary row and does not replace the mean.

**Three tip-seed networks retrained.** GINE tip s43 and s44 and SAGE+AE tip s44 had first resumed from checkpoints of a failed attempt in which 21–76% of the batches of their first 1–5 epochs had been skipped (out of GPU memory; Work report, deviation 3). They were retrained from scratch on 2026-12-11 (every epoch used every batch) and replace the resumed runs everywhere in this report. This moved the e_8_1 mean by +0.0004 test AP and the tip-network means by +0.0042 (GINE) and −0.0016 (SAGE+AE). The fresh-address result (e_8_5), the as-of networks and every seed-42 number are unchanged.

**Intervals.** 95% intervals from a paired bootstrap with 1,000 draws, the same draws for every model.
- **Primary:** Louvain groups recomputed per split ("Louvain").
- **Sensitivity:** linked-transaction components ("components"); dominated by one cluster (the largest holds 16.1% of test).
- **Independent graphs** ("iid"), for comparison with the paper's published intervals.

Intervals belong to single runs (one seed). The seed means carry an SD over three seeds instead.

**Thresholds.** Operating points use the group-aware out-of-fold threshold. The published e_8_1 operating point used the original protocol, which is reproduced exactly in `reports/gate.csv`.

---

## 1. Headline: the two named results (decisions 0.1 and 0.2)

| Result | Ensemble | Members | Test AP | ROC AUC | Era-neutral AP | AP without Cerber/Locky | Macro family AP | No-overlap AP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Fresh-address** (as-of statistics) | **e_8_5** | 7 | **0.8537 ± 0.0020** | **0.9527 ± 0.0013** | 0.8333 ± 0.0029 | 0.7239 ± 0.0033 | 0.2021 ± 0.0007 | 0.8599 ± 0.0023 |
| **Retrospective** (tip statistics) | e_8_1 | 9 | **0.8628 ± 0.0012** | **0.9559 ± 0.0005** | 0.8453 ± 0.0012 | 0.7405 ± 0.0025 | 0.2152 ± 0.0064 | 0.8672 ± 0.0012 |

Per seed (test AP / ROC AUC; validation AP out of fold):

| Result | Seed 42 | Seed 43 | Seed 44 | Validation AP (42 / 43 / 44) |
| --- | --- | --- | --- | --- |
| e_8_5 | 0.8545 / 0.9536 | 0.8552 / 0.9534 | 0.8514 / 0.9513 | 0.8548 / 0.8571 / 0.8554 |
| e_8_1 | 0.8617 / 0.9555 | 0.8627 / 0.9558 | 0.8640 / 0.9565 | 0.8646 / 0.8664 / 0.8646 |

Operating point (mean ± SD over seeds):

| Result | Precision | Recall | False-alarm rate | Anomalies caught at 300 false alarms | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| e_8_5 | 0.912 ± 0.016 | 0.604 ± 0.018 | 1.00% ± 0.22 | 3,738 ± 27 | 0.0486 | 0.0027 |
| e_8_1 | 0.913 ± 0.003 | 0.621 ± 0.005 | 1.00% ± 0.04 | 3,835 ± 26 | 0.0468 | 0.0031 |

The threshold moves more between seeds than AP does: for e_8_5 precision and recall at threshold vary by about ±0.017, AP by ±0.002 (e_8_1's three thresholds happen to land close together). Anomalies at a fixed 300 false alarms is the steadier operating-point number.

**Seed-averaged ensembles (secondary row):**

| Result | Test AP | ROC AUC | Era-neutral AP | Validation AP | Gain over the seed-42 run [Louvain] |
| --- | --- | --- | --- | --- | --- |
| e_8_5 seed-averaged | 0.8559 | 0.9536 | 0.8355 | 0.8582 | +0.0014 [+0.0006, +0.0023] |
| e_8_1 seed-averaged | 0.8648 | 0.9566 | 0.8473 | 0.8678 | +0.0030 [+0.0018, +0.0042] |

### Fresh − retrospective (pre-registered comparison 0.5)

| Pair | Test ΔAP [Louvain] | Components | Validation ΔAP [Louvain] |
| --- | --- | --- | --- |
| Seed 42 | −0.0072 [−0.0097, −0.0048] | [−0.0096, −0.0046] | −0.0098 [−0.0128, −0.0071] |
| Seed 43 | −0.0075 [−0.0100, −0.0052] | [−0.0097, −0.0052] | −0.0093 [−0.0123, −0.0066] |
| Seed 44 | −0.0126 [−0.0152, −0.0102] | [−0.0153, −0.0097] | −0.0092 [−0.0118, −0.0065] |
| **Mean ± SD over seeds** | **−0.0091 ± 0.0031** | | −0.0094 ± 0.0003 |
| Seed-averaged ensembles | −0.0088 [−0.0110, −0.0067] | [−0.0112, −0.0066] | −0.0096 [−0.0123, −0.0073] |

ROC AUC, seed 42: −0.0019 [−0.0032, −0.0004].

**Reading.** Information from after each graph's own time is worth about 0.009 test AP to the final ensemble. Every seed's interval excludes 0, so the cost is real; it is small next to the gap to any earlier fresh-address number (section 3).

**e_8_5** is e_6_1x with its two typed graph networks replaced by the as-of GINE and as-of SAGE+AE. Members:
- SAGE+AE as-of, v_12_2;
- GINE as-of, v_12_2;
- tree models on set v3 and v3 family-balanced, plus the set-v1 tree;
- the exact as-of v4a tree pair, v_17_0 and v_17_1.

Every input is counted as of each graph's last block: exact per-address counters at that height (`reports/decision_0_4.json`; the exact pass is Work report step 2).

**Stop rule (decision 0.6) not triggered.** All 17 models shared with the 8 December ladder run give identical numbers in the final run (largest absolute difference 0). In the clean-seed run, all 29 models not touched by the retrain are identical to the final run (only the artifact folder differs). The published ensembles reproduce their published test AP exactly: e_8_1 0.8617, e_7_0 0.8476, e_6_1 0.8356, e_6_0 0.8426.

## 2. Choosing the fresh-address result (decisions 0.1 and 0.3, clarification C28)

Unchanged from the draft; the choice was made on seed 42 before any seed run.

**Rule.** Written and committed (`report/select_fresh.py`, vm-dev 0cc3945) before the ladder output existed.
1. Highest group-aware out-of-fold validation AP.
2. Candidates within 0.003 of it, or whose Louvain interval of the validation difference contains 0, count as equivalent.
3. Among equivalent candidates, keep the one with the fewest members.

Test numbers are not read. Candidates are e_8_3x, e_8_4, e_8_5 and e_8_6 (e_8_3 on the approximate table is not eligible: C32 requires the exact table once the exact pass succeeded). Output: `reports/decision_0_1.json`.

| Candidate | Members | Validation AP (out of fold) | Δ vs best | Louvain interval of Δ | Equivalent |
| --- | --- | --- | --- | --- | --- |
| e_8_6 | 9 | 0.8562 | — | — | best |
| e_8_4 | 9 | 0.8554 | +0.0008 | [−0.0006, +0.0025] | yes |
| **e_8_5** | **7** | 0.8548 | +0.0014 | [+0.0006, +0.0024] | yes (\|Δ\| ≤ 0.003) |
| e_8_3x | 8 | 0.8526 | +0.0036 | [+0.0017, +0.0056] | no |

**Chosen: e_8_5.** The same choice follows with components as the cluster unit. On test, e_8_6 scores 0.0013 higher than e_8_5 (Louvain [0.0005, 0.0021]), within the pre-registered equivalence margin; e_8_6 is reported as a descriptive row.

## 3. The as-of ladder against its tip mirrors (pre-registered comparison 0.5)

Seed 42; the ensembles of the ladder have no seed repeats except e_8_5 and e_8_1 (section 1). Output: `reports/results_final_group_oof*` (identical to the 8 December ladder run).

| As-of ensemble | Test AP | Tip mirror | Test AP | Δ as-of − tip [Louvain] | Δ on validation |
| --- | --- | --- | --- | --- | --- |
| e_6_1x (trees: exact v4a pair) | 0.8395 | e_6_0 | 0.8426 | −0.0031 [−0.0047, −0.0016] | −0.0020 |
| e_7_0a (+ exact v5a pair) | 0.8435 | e_7_0 | 0.8476 | −0.0041 [−0.0060, −0.0024] | −0.0045 |
| e_8_3x (+ GINE as-of) | 0.8500 | e_9_3 | 0.8572 | −0.0073 [−0.0099, −0.0046] | −0.0094 |
| e_8_4 (+ GINE and SAGE+AE as-of) | 0.8536 | e_9_4 | 0.8599 | −0.0063 [−0.0088, −0.0037] | −0.0083 |
| **e_8_5** (as-of GNNs replace the typed GNNs) | **0.8545** | e_9_5 | 0.8608 | −0.0063 [−0.0088, −0.0037] | −0.0080 |
| e_8_6 (e_8_5 + exact v5a pair) | 0.8558 | e_8_1 | 0.8617 | −0.0059 [−0.0086, −0.0035] | −0.0084 |

**The new fresh-address result against the paper's** (now with intervals):

| Pair | Test ΔAP [Louvain] | Components | Validation ΔAP [Louvain] |
| --- | --- | --- | --- |
| e_8_5 − e_6_1x (trees only, exact table) | +0.0150 [+0.0127, +0.0175] | [+0.0115, +0.0184] | +0.0129 [+0.0101, +0.0159] |
| e_8_5 − e_6_1 (the paper's 0.836) | +0.0188 [+0.0163, +0.0217] | [+0.0149, +0.0228] | +0.0139 [+0.0104, +0.0175] |

### Single networks, three seeds

| Network | Test AP, mean ± SD | ROC AUC | Validation AP | Per seed (test AP 42 / 43 / 44) |
| --- | --- | --- | --- | --- |
| GINE tip (v_12_0) | 0.8487 ± 0.0023 | 0.9491 ± 0.0007 | 0.8528 ± 0.0028 | 0.8472 / 0.8476 / 0.8514 |
| SAGE+AE tip (v_12_0) | 0.8495 ± 0.0023 | 0.9497 ± 0.0007 | 0.8488 ± 0.0026 | 0.8477 / 0.8521 / 0.8488 |
| GINE as-of, exact table (v_12_2) | 0.8384 ± 0.0001 | 0.9452 ± 0.0007 | 0.8421 ± 0.0014 | 0.8385 / 0.8384 / 0.8383 |
| SAGE+AE as-of, exact table (v_12_2) | 0.8410 ± 0.0064 | 0.9468 ± 0.0028 | 0.8425 ± 0.0047 | 0.8435 / 0.8458 / 0.8337 |

| As-of − tip, per seed | Seed 42 [Louvain] | Seed 43 | Seed 44 | Mean ± SD |
| --- | --- | --- | --- | --- |
| GINE | −0.0087 [−0.0133, −0.0040] | −0.0092 [−0.0138, −0.0053] | −0.0131 [−0.0172, −0.0090] | −0.0103 ± 0.0024 |
| SAGE+AE | −0.0042 [−0.0077, −0.0009] | −0.0063 [−0.0100, −0.0026] | −0.0151 [−0.0187, −0.0117] | −0.0086 ± 0.0058 |

**Reading.**
1. Every as-of ensemble is below its tip mirror, by 0.003–0.007 test AP; for the named pair the n = 3 mean is −0.0091.
2. Node-level statistics carry more future information than graph-level ones: −0.006 to −0.007 for ensembles with per-node statistics, against −0.003 to −0.004 for tree-only ones.
3. The per-node signal survives the exact as-of pass. The as-of networks lift the fresh-address result by +0.015 over trees alone (e_6_1x), and by +0.019 over the paper's current number (e_6_1, 0.836). Both intervals are far from 0.
4. Single networks mostly vary more between seeds (SD up to 0.006; the GINE as-of seeds happen to agree to 0.0001) than the ensembles (SD 0.001–0.003). Every per-seed as-of − tip difference of a single network is negative with an interval that excludes 0 (−0.0042 to −0.0151). Before the clean retrain, the resumed GINE tip s44 (0.8390) made its difference look like −0.0007 [−0.0044, +0.0031]; that outlier came from the skipped batches. Network-level as-of vs tip comparisons should still be stated as means with their SD, not from one seed.

## 4. Controls and baselines (pre-registered comparisons 0.5)

### Placement control (W4.5, C11, C31)

Does it matter that the chain statistics sit on the nodes where they belong? Both controls are compared with GINE v_12_0 (tip statistics on each node), seed 42.
- **(i) Shuffle** (`v_14_0`): the same per-node statistics, shuffled among the nodes within each graph (seeded, the same transform in train, validation and test).
- **(ii) Graph-level instead** (`v_14_1`): GINE with typed nodes and no per-node statistics, given the graph-level set v5 (the same chain information as graph-level summaries).

| Model | Test AP | ROC AUC | Era-neutral AP | Macro family AP | Validation AP | Δ vs GINE v_12_0 [Louvain] | Δ validation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GINE v_12_0 (per-node, in place) | 0.8472 | 0.9485 | 0.8311 | 0.184 | 0.8532 | — | — |
| (i) shuffled within graph | 0.8149 | 0.9355 | 0.7881 | 0.148 | 0.8142 | −0.0323 [−0.0377, −0.0268] | −0.0390 |
| (ii) graph-level set v5 | 0.8255 | 0.9383 | 0.8053 | 0.179 | 0.8270 | −0.0217 [−0.0261, −0.0171] | −0.0263 |

ROC AUC differences: (i) −0.0130 [−0.0156, −0.0106], (ii) −0.0103 [−0.0129, −0.0078].

**Reading.** Placement matters. Shuffling the same statistics within each graph costs 0.032 AP, and giving the network the same information as graph-level summaries costs 0.022. Both losses are 9–14 times the GINE tip seed SD (0.0023) and their intervals are far from 0. This supports the paper's abstract-level claim that the statistics help *because they are attached to the right nodes*, not only because they are present.

### 2024 GINE (W4.1, C6, C7, C30)

The literal 2024 network (`graph_gine_2024`: 2 GINE layers, width 16, max pooling; 1,719 / 1,982 parameters) and the 2024 optimiser. Definitions and deviations: `reports/w4/gine_2024_appendix.md`.
- **(a) Thesis inputs** (`v_13_0`): address-only graph projected from the cache, 3 node and 6 edge features.
- **(b) Thesis architecture on our inputs** (`v_13_1`): the same network on our typed graph with our node and edge features.

| Model | Test AP | ROC AUC | Era-neutral AP | Macro family AP | Validation AP |
| --- | --- | --- | --- | --- | --- |
| 2024 GINE (a), thesis inputs | 0.5954 | 0.8116 | 0.5723 | 0.068 | 0.5981 |
| 2024 GINE (b), our inputs | 0.7158 | 0.8920 | 0.6893 | 0.091 | 0.7282 |

| Pair (primary: vs the fresh-address result, C30) | Test ΔAP [Louvain] | Components | Validation ΔAP |
| --- | --- | --- | --- |
| **e_8_5 − 2024 GINE (a)** | **+0.2591 [+0.2353, +0.2817]** | [+0.2159, +0.3046] | +0.2567 |
| e_8_5 − 2024 GINE (b) | +0.1387 [+0.1241, +0.1526] | [+0.1117, +0.1662] | +0.1266 |
| e_8_1 − 2024 GINE (a) | +0.2663 [+0.2422, +0.2897] | [+0.2223, +0.3126] | +0.2665 |
| e_8_1 − 2024 GINE (b) | +0.1459 [+0.1306, +0.1608] | [+0.1188, +0.1745] | +0.1364 |
| 2024 (a) − 2024 (b) (inputs alone) | −0.1204 [−0.1379, −0.1032] | [−0.1421, −0.0971] | −0.1301 |

**Reading.** Of the +0.26 AP between the 2024 baseline and the fresh-address result, about 0.12 comes from the inputs (our typed graph and features in the same small network) and about 0.14 from the rest of the present system (larger networks, chain statistics, tree models and the stacker).

### Simple baselines and tree models (W4.2–4.3, W3)

| Model | Set v1 | Set v5 (tip) | Set v4a |
| --- | --- | --- | --- |
| Logistic regression | 0.405 | 0.627 | 0.582 |
| Random forest | 0.755 | 0.826 | 0.816 |
| Gradient-boosted trees (paper) | 0.760 | 0.842 | 0.829 (approximate) / 0.835 (exact) |

- **BitcoinHeist Tier 1** (target income and receive degree): random forest 0.528, gradient-boosted trees 0.485. The full six-feature Tier 2 version was not built (section 9).

**Tree seeds** (test AP over seeds 42/43/44, mean ± SD): exact v4a 0.8336 ± 0.0009; exact v5a 0.8373 ± 0.0011; v4a from the export 0.8296 ± 0.0009. The seed-42 export retrains are bit-identical to the stored models.

**Group-subsampled trees** (5 draws of 80% of the training Louvain groups), test AP: v1 0.757 ± 0.004, v3 0.808 ± 0.002, v4a_exact 0.828 ± 0.001, v5 0.838 ± 0.002. The ranking v1 < v3 < v4a < v5 holds in every draw.

## 5. Operating view of the fresh-address result (W4.4, W5.6)

Seed 42, both named results at their own out-of-fold threshold, with the review band (review threshold from the paper's review-recall 0.9 rule).

| | e_8_5 (fresh) | e_8_1 (retrospective) |
| --- | --- | --- |
| Flagged / reviewed graphs | 4,015 / 7,265 | 4,306 / 6,171 |
| Recall, flag / flag + review | 0.585 / 0.899 | 0.618 / 0.891 |
| Share of whites in review | 14.1% | 11.8% |
| False alarms, random whites | 286 / 28,559 | 360 / 28,559 |
| False alarms, exchange customers | 6 / 7,737 | 17 / 7,737 |
| Other false alarms | lightning 1 / 456; donation 1 / 1 | none |
| Precision at an assumed base rate of 0.1% / 1% / 5% (flag) | 0.069 / 0.429 / 0.797 | 0.058 / 0.383 / 0.763 |

Recall with flag + review by category (e_8_5 / e_8_1): ransomware 0.985 / 0.983; scam 0.854 / 0.840; extortion 0.864 / 0.839; illicit service 0.834 / 0.819; ransomware (reported) 0.831 / 0.827; theft 0.710 / 0.745; sanctions 0.676 / 0.647; terrorism 0.581 / 0.581.

This is Table 16 and the review-band table for the fresh-address result. At a realistic base rate (≤ 1%) most flags of either model are false alarms; the paper should state the base rate behind any precision it quotes.

## 6. Generalisation (W5)

Unchanged from the draft (tree models, seed 42).

**Forward in time** (`reports/generalisation.json`): tree models trained only on graphs before a cut year, scored on test graphs after it.

| Cut | Set | Trained on all years | Trained before the cut | Random subset of the same size |
| --- | --- | --- | --- | --- |
| 2020 | v3 | 0.696 | 0.452 | 0.684 |
| 2020 | v4a_exact | 0.731 | 0.479 | 0.708 |
| 2021 | v3 | 0.746 | 0.500 | 0.742 |
| 2021 | v4a_exact | 0.777 | 0.470 | 0.772 |

The loss comes from time, not from training-set size. Families first seen after the cut, mostly Deadbolt, fall to 0.156.

**Leave one source out** (`reports/loso.json`): held-out source's test anomalies against all test whites, AP of the held-out model / full model.

| Held-out source | v3 | v4a_exact |
| --- | --- | --- |
| Ransomwhere-exclusive | 0.071 / 0.451 | 0.103 / 0.558 |
| WatchYourBack | 0.255–0.348 / 0.597–0.707 | 0.297–0.313 / 0.645–0.731 |
| Real-CATS | 0.260–0.420 / 0.538–0.644 | 0.284–0.454 / 0.592–0.685 |

For Real-CATS, recall at the held-out model's own threshold is 0.004–0.011.

**Test-set exclusions** (stored e_8_1): all 0.862; without Real-CATS anomalies 0.929; without every anomaly any Real-CATS table names 0.911; without the 15 Conti graphs 0.861.

**Evasion:** moving the anomalies' counterparty-degree features to the white medians gives 0.835 → 0.773 for v4a_exact and 0.842 → 0.790 for v5. Both end below v3 without chain features (0.812).

**Inference time:** tree model about 29 ms per address on CPU (19 ms of it reading the record); GNN about 1.9 ms per graph, batched on GPU. Building a new address's graph is not measured.

## 7. Contingencies named in the plan

| Contingency | Outcome |
| --- | --- |
| e_8_3 ≤ e_6_1 (as-of GNNs add nothing) | **No.** e_8_3x 0.8500 vs e_6_1x 0.8395; e_8_5 − e_6_1x +0.0150 [+0.0127, +0.0175]. |
| The exact as-of pass removes the as-of gain | **No, it shrinks it.** Approximate → exact: v4a tree 0.829 → 0.835 (higher); GINE as-of validation AP 0.8469 (approximate table) → 0.8406 (exact table, retrained). The exact-table e_8_5 is still +0.019 above the paper's e_6_1. |
| The seed SD absorbs the e_8_1 gain | **No for the gain over e_7_0; yes for the gain over e_8_0.** e_8_1 seed SD 0.0012. Its gain over e_7_0 (+0.0141 [+0.0116, +0.0166], seed 42; +0.0152 with the n = 3 mean) is about 12 times that. Its gain over e_8_0 (+0.0008 [+0.0001, +0.0015]; the component interval crosses 0) is smaller than the seed SD, so e_8_1 and e_8_0 should be called equivalent, as decision 0.3 does on validation. |

## 8. Claims that must change

| Where | Current text (snapshot) | Change |
| --- | --- | --- |
| Abstract | "with the statistics approximated at each graph's own time, the best ensemble so far reaches AP 0.836 (update with e_8_3)" | Lead with the fresh-address result (decision 0.1): "With chain statistics counted exactly as of each graph's own time, the ensemble reaches AP 0.854 ± 0.002 and ROC AUC 0.953 ± 0.001 (mean ± SD over three seeds); with statistics counted to the end of the chain, AP 0.863 ± 0.001." |
| Abstract (placement claim) | Statistics on the nodes help | Now measured: shuffling them within each graph costs 0.032 AP, and giving them as graph-level summaries costs 0.022 (section 4). |
| §8.6 ^x14 | As-of statistics "estimated … under the assumption of uniform activity … approximates, but does not guarantee" | Describe the exact pass: per-address counters replayed block by block to each graph's last block; all 351,501 graphs; equal to the tip tables at the end; 0 mismatches in 2.8M sampled rows. |
| Table 13, two pending rows | "GINE trained on as-of statistics: pending"; "Ensemble … as of the graph: pending (e_8_3)" | GINE as-of (exact) 0.8384 ± 0.0001 / 0.945 (n = 3; seed 42 era-neutral 0.816). Ensemble e_8_5 0.854 ± 0.002 / 0.953 ± 0.001 / era-neutral 0.833 ± 0.003. Replace the v4a row with exact v4a 0.834 ± 0.001 / 0.945, and add SAGE+AE as-of 0.841 ± 0.006 / 0.947. |
| ^x15, ^x16 | "as-of … approximately"; 0.836 is "an upper bound for a strictly no-future setting" | No longer an estimate. The approximate table leaked: a GINE trained on it lost 0.0064 validation AP when scored on exact statistics (decision 0.4, material). Drop "upper bound" (claim 30 in `reports/claims_to_recheck.md`). |
| Headline tables (e_8_1 rows) | Single-seed numbers | Add mean ± SD over three seeds (e_8_1 0.8628 ± 0.0012 / 0.9559 ± 0.0005) and the seed-averaged row (0.865 / 0.957) as secondary. |
| e_8_1 vs e_8_0 | e_8_1 chosen as the better ensemble | The difference (+0.0008) is below the e_8_1 seed SD (0.0012); state them as equivalent and give the decision-0.3 reason for keeping e_8_1. |
| Baselines section / Table 8 | 2024 GINE row missing or unmeasured | 2024 GINE (a) 0.595 / 0.812; (b) 0.716 / 0.892. The fresh-address result is +0.259 [+0.235, +0.282] above (a). |
| §10 L1 (future information) | "as-of networks are still being measured … exact counts … would need a further chain pass" | Done: the fresh-address result uses exact as-of counts and costs 0.009 ± 0.003 AP against the retrospective one. What remains: the target's own graph still covers its whole history up to its end block. |
| §10 (new limitations) | — | Forward in time and leave-one-source-out (section 6): pre-cut training costs 0.24–0.31 AP; an unseen source costs 0.22–0.46 AP. Precision at a realistic base rate (section 5). |
| §11 Conclusion | "The networks need as-of statistics and more seeds" | Both done: as-of networks on exact counts, three seeds for both named results and all four networks. |

All other number changes are in `reports/paper_number_diff.csv`: 736 numbers, 18 changed, none of them a headline number. Claim-by-claim verdicts: `reports/claims_to_recheck.md`. The CHECK answers with ready-to-paste sentences: `reports/check_closure_draft.md`. Table 4, Table 16 and the §5/§7 edits made on the author's request on 2026-12-06 are listed in the Work report.

## 9. What was cut, and why

All Tier 1 items are done, and every seed pair is complete. Not run:

| Item | Tier | Why |
| --- | --- | --- |
| BitcoinHeist full six features | 2 | Needs a re-implementation (2–3 dev days plus a disk slot) and the CSV validation; design ready in `reports/w4/bitcoinheist_design.md`. The Tier 1 partial baseline is reported. |
| Repeated re-splits | 2 | Replaced by group-subsampled trees (C23), which answer the same question (is the ranking an artefact of one training set) without touching cache_v4. |
| Placement (ii′), pooled summaries readout | 2, optional | Descriptive only (C31); (i) and (ii) answer the pre-registered comparison. |
| Forward-in-time GINE, family hold-out of the final networks, GCN / GraphSAGE / GAT layer comparison | 3 | Not reached; first in the §10 cut order. |
| Elliptic++ | deferred | No local copy; downloads were not approved. |

## 10. Decisions needed from the author

1. **Data release (open, needed before these reports are final).** What is released, where, and under which licence. Evidence per source is in `paper_run/Run plan (executed).md` §11; Real-CATS is kept for research use and its licence wording is an author item; Conti adds no labels.
2. **Headline wording.** Decision 0.1 makes the abstract lead with e_8_5, AP 0.854 ± 0.002 (n = 3), with e_8_1 0.863 ± 0.001 beside it. Confirm the sentence in section 8.
3. **Framing of the new limitations.** The temporal and source-shift losses (section 6) are large. How strongly should §10 state them, and should the abstract mention them?
4. **e_8_1 vs e_8_0.** Accept stating them as equivalent (section 7)?
5. ~~Clean retrain of three tip-seed networks~~ **Done** (author, 2026-12-11: "Yes, retrain them"); numbers updated, see the note at the top.
6. **Kaggle upload** of models or data: undecided; it depends on item 1.
