# Results report: paper re-validation run

**Draft 1, 2026-12-08. Provisional.** All new-model numbers below are from **seed 42 only**. Decision 0.2 makes the headline numbers means ± SD over seeds 42/43/44. Those runs are queued (GPU, about 5 days). Published numbers re-computed by the harness are final.

- Paper text these numbers refer to: `reports/paper_snapshot.md` (SHA-256 `e24f885d…3b48`).
- Decisions: `runs/DECISIONS.md`.
- Run log: `runs/RUNLOG.csv`.
- Step-by-step account: `reports/Work report.md`.

Every metric is on the 43,800 test graphs of split_v4, unless a row says validation.

**Intervals.** They are 95% intervals from a paired bootstrap with 1,000 draws.
- **Primary:** clusters are Louvain groups recomputed per split ("Louvain").
- **Sensitivity:** linked-transaction components ("components"). These are dominated by one cluster: the largest holds 16.1% of test.
- **Independent graphs:** shown for comparison with the paper's published intervals ("iid").

**Thresholds.** Operating points use the new group-aware out-of-fold threshold. The published e_8_1 operating point used the original protocol, which is reproduced exactly in `reports/gate.csv`.

---

## 1. Headline: the two named results (decision 0.1)

| Result | Ensemble | Members | Test AP [Louvain] | ROC AUC [Louvain] | Era-neutral AP | AP without Cerber/Locky | Macro family AP | No-overlap AP | Precision / recall / false-alarm rate at threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Fresh-address** (as-of statistics) | **e_8_5** | 7 | **0.8545** [0.8386, 0.8691] | **0.9536** [0.9489, 0.9578] | 0.8330 | 0.7243 | 0.2014 | 0.8610 | 0.927 / 0.585 / 0.79% |
| **Retrospective** (tip statistics) | e_8_1 | 9 | **0.8617** [0.8459, 0.8760] | **0.9555** [0.9503, 0.9602] | 0.8446 | 0.7381 | 0.2093 | 0.8666 | 0.912 / 0.618 / 1.01% (published protocol: 0.921 / 0.607 / 0.89%) |

**Difference, fresh − retrospective: −0.0072 AP.**

| Interval | Range |
| --- | --- |
| Louvain | [−0.0097, −0.0048] |
| Components | [−0.0096, −0.0046] |
| Validation (Louvain) | −0.0098 [−0.0128, −0.0071] |

Information from after each graph's own time is worth about 0.007 test AP to the final ensemble. The cost is real (the interval excludes 0) but small.

**e_8_5** is e_6_1x with its two typed graph networks replaced by the as-of GINE and as-of SAGE+AE. Its members are:
- SAGE+AE as-of, v_12_2;
- GINE as-of, v_12_2;
- tree models on set v3 and v3 family-balanced, plus the set-v1 tree;
- the exact as-of v4a tree pair, v_17_0 and v_17_1.

Every input is counted as of each graph's last block: exact per-address counters at that height (`reports/decision_0_4.json`; exact pass: Work report step 2 and `runs/STATE.md`).

**Stop rule (decision 0.6) not triggered.** In the same harness run, the published ensembles reproduce their published test AP exactly: e_8_1 0.8617, e_7_0 0.8476, e_6_1 0.8356, e_6_0 0.8426.

## 2. Choosing the fresh-address result (decisions 0.1 and 0.3, clarification C28)

**Rule.** It was written and committed (`report/select_fresh.py`, vm-dev 0cc3945) before the ladder output existed.
1. Highest group-aware out-of-fold validation AP.
2. Candidates within 0.003 of it, or whose Louvain interval of the validation difference contains 0, count as equivalent.
3. Among equivalent candidates, keep the one with the fewest members.

Test numbers are not read. Candidates are e_8_3x, e_8_4, e_8_5 and e_8_6. e_8_3 on the approximate table is not eligible, because C32 requires the exact table once the exact pass succeeded. Output: `reports/decision_0_1.json`.

| Candidate | Members | Validation AP (out of fold) | Δ vs best | Louvain interval of Δ | Equivalent |
| --- | --- | --- | --- | --- | --- |
| e_8_6 | 9 | 0.8562 | — | — | best |
| e_8_4 | 9 | 0.8554 | +0.0008 | [−0.0006, +0.0025] | yes |
| **e_8_5** | **7** | 0.8548 | +0.0014 | [+0.0006, +0.0024] | yes (\|Δ\| ≤ 0.003) |
| e_8_3x | 8 | 0.8526 | +0.0036 | [+0.0017, +0.0056] | no |

**Chosen: e_8_5.** The same choice follows with components as the cluster unit.

For the record: on test, e_8_6 scores 0.0013 higher than e_8_5 (Louvain [0.0005, 0.0021]). That is within the pre-registered equivalence margin. The choice stays with e_8_5, and e_8_6 is reported as a descriptive row.

## 3. The as-of ladder against its tip mirrors (pre-registered comparison 0.5)

Output: `reports/results_ladder_group_oof*`.

| As-of ensemble | Test AP | Tip mirror | Test AP | Δ as-of − tip [Louvain] | Δ on validation |
| --- | --- | --- | --- | --- | --- |
| e_6_1x (trees: exact v4a pair) | 0.8395 | e_6_0 | 0.8426 | −0.0031 [−0.0047, −0.0016] | −0.0020 |
| e_7_0a (+ exact v5a pair) | 0.8435 | e_7_0 | 0.8476 | −0.0041 [−0.0060, −0.0024] | −0.0045 |
| e_8_3x (+ GINE as-of) | 0.8500 | e_9_3 | 0.8572 | −0.0073 [−0.0099, −0.0046] | −0.0094 |
| e_8_4 (+ GINE and SAGE+AE as-of) | 0.8536 | e_9_4 | 0.8599 | −0.0063 [−0.0088, −0.0037] | −0.0083 |
| **e_8_5** (as-of GNNs replace the typed GNNs) | **0.8545** | e_9_5 | 0.8608 | −0.0063 [−0.0088, −0.0037] | −0.0080 |
| e_8_6 (e_8_5 + exact v5a pair) | 0.8558 | e_8_1 | 0.8617 | −0.0059 [−0.0086, −0.0035] | −0.0084 |

Single networks:

| Network | As-of, exact table (v_12_2) | Tip (v_12_0) | Δ [Louvain] |
| --- | --- | --- | --- |
| GINE | 0.8385 (validation 0.8406, best epoch 32) | 0.8472 | −0.0087 [−0.0133, −0.0040] |
| SAGE+AE | 0.8435 (validation 0.8401, best epoch 38) | 0.8477 | −0.0042 [−0.0077, −0.0009] |

**Reading.**
1. Every as-of row is below its tip mirror, by 0.003–0.007 test AP.
2. Node-level statistics carry more future information than graph-level ones: −0.006 to −0.007 for ensembles with per-node statistics, against −0.003 to −0.004 for tree-only ones.
3. The per-node signal survives the exact as-of pass.
   - The as-of networks lift the fresh-address result from 0.8395 (e_6_1x, trees only) to 0.8545, a +0.015 point difference.
   - The interval for this pair is not in this run; it will be added in the final run.
   - The paper's current fresh-address number, e_6_1 at 0.836, therefore rises by about 0.019.

## 4. Claims that must change

| Where | Current text (snapshot) | Change |
| --- | --- | --- |
| Abstract | "with the statistics approximated at each graph's own time, the best ensemble so far reaches AP 0.836 (update with e_8_3)" | Lead with the fresh-address result (decision 0.1): "With chain statistics counted exactly as of each graph's own time, the ensemble reaches AP 0.855 and ROC AUC 0.954 ==(seed mean ± SD pending)==; with statistics counted to the end of the chain, AP 0.862." |
| §8.6 ^x14 | As-of statistics "estimated … under the assumption of uniform activity … approximates, but does not guarantee" | Describe the exact pass: per-address counters replayed block by block to each graph's last block; all 351,501 graphs; equal to the tip tables at the end; 0 mismatches in 2.8M sampled rows. |
| Table 13, two pending rows | "GINE trained on as-of statistics: pending"; "Ensemble … as of the graph: pending (e_8_3)" | GINE as-of (exact) 0.839 / 0.946 / era-neutral 0.816. Ensemble e_8_5 0.855 / 0.954 / 0.833. Also replace the v4a row with exact v4a 0.835 / 0.945, and add SAGE+AE as-of 0.844 / 0.948 / 0.824. |
| ^x15, ^x16 | "as-of … approximately"; 0.836 is "an upper bound for a strictly no-future setting" | No longer an estimate. The approximate table leaked: a GINE trained on it lost 0.0064 validation AP when scored on exact statistics (decision 0.4, material). Drop "upper bound" (claim 30 in `reports/claims_to_recheck.md`). |
| §10 L1 (future information) | "as-of networks are still being measured … exact counts … would need a further chain pass" | Done: the fresh-address result uses exact as-of counts. What remains: the target's own graph still covers its whole history up to its end block. |
| §11 Conclusion | "The networks need as-of statistics and more seeds" | As-of networks: done. Seeds: pending (n = 3, about December 13). |
| §10 (new limitations) | — | Forward in time and leave-one-source-out (section 7 below): pre-cut training costs 0.24–0.31 AP; an unseen source costs 0.22–0.46 AP. |

All other number changes are in `reports/paper_number_diff.csv`: 736 numbers, 18 changed, none of them a headline number. The claim-by-claim verdicts are in `reports/claims_to_recheck.md`, and the CHECK answers with ready-to-paste sentences in `reports/check_closure_draft.md`. The final report will merge them into one edit list.

## 5. Contingencies named in the plan

| Contingency | Outcome (seed 42) |
| --- | --- |
| e_8_3 ≤ e_6_1 (as-of GNNs add nothing) | **No.** e_8_3x 0.8500 vs e_6_1x 0.8395; e_8_5 0.8545. |
| The exact as-of pass removes the as-of gain | **No, it shrinks it.** Approximate → exact: v4a tree 0.829 → 0.835 (higher). GINE as-of trained on the exact table: validation AP 0.8406, versus 0.8469 for the approximate-table network on its own table. |
| The seed SD absorbs the e_8_1 gain | **Pending** (tip seeds s43/s44 queued). |

## 6. Baselines (W4) and tree models (W3)

| Model | Set v1 | Set v5 (tip) | Set v4a |
| --- | --- | --- | --- |
| Logistic regression | 0.405 | 0.627 | 0.582 |
| Random forest | 0.755 | 0.826 | 0.816 |
| Gradient-boosted trees (paper) | 0.760 | 0.842 | 0.829 (approximate) / 0.835 (exact) |

- **BitcoinHeist Tier 1** (target income and receive degree): random forest 0.528, gradient-boosted trees 0.485.
- **2024 GINE:** pending. (b) is training now; (a) follows.

**Tree seeds** (test AP over seeds 42/43/44, mean ± SD):
- exact v4a 0.8336 ± 0.0009;
- exact v5a 0.8373 ± 0.0011;
- v4a from the export 0.8296 ± 0.0009.

The seed-42 export retrains are bit-identical to the stored models.

**Group-subsampled trees** (5 draws of 80% of the training Louvain groups):

| Set | Test AP |
| --- | --- |
| v1 | 0.757 ± 0.004 |
| v3 | 0.808 ± 0.002 |
| v4a_exact | 0.828 ± 0.001 |
| v5 | 0.838 ± 0.002 |

The ranking v1 < v3 < v4a < v5 holds in every draw.

## 7. Generalisation (W5)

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

**Test-set exclusions** (stored e_8_1):

| Test set | AP |
| --- | --- |
| All | 0.862 |
| Without Real-CATS anomalies | 0.929 |
| Without every anomaly any Real-CATS table names | 0.911 |
| Without the 15 Conti graphs | 0.861 |

**Evasion:** moving the anomalies' counterparty-degree features to the white medians gives 0.835 → 0.773 for v4a_exact and 0.842 → 0.790 for v5. Both end below v3 without chain features (0.812).

**Inference time:**
- Tree model: about 29 ms per address on CPU, 19 ms of it reading the record.
- GNN: about 1.9 ms per graph, batched on GPU.
- Building a new address's graph is not measured.

## 8. Still running or queued (as of 2026-12-08 08:45)

**GPU, in order:**
1. 2024 GINE (b), running since 03:42.
2. 2024 GINE (a).
3. Tip seeds: GINE and SAGE+AE, s43 and s44.
4. As-of seeds for e_8_5: GINE and SAGE+AE v_12_2, s43 and s44.
5. Placement controls (i) and (ii).

**CPU, after the seeds:**
- seed ensembles e_8_1_s43/_s44 and e_8_5_s43/_s44, plus the seed-averaged rows;
- the final harness run, which adds the e_8_5 − e_6_1x interval.

Expected end: about December 13–14.

## 9. Decisions needed from the author

1. **Data release** (open): what is released, where, and under which licence. This is needed before the final reports. The evidence on licences per source is in `paper_run/Run plan (executed).md` §11.
2. **Headline confirmation.** Decision 0.1 makes the abstract lead with the fresh-address result: e_8_5, 0.855 at seed 42, with the retrospective result 0.862 beside it. Confirm the wording once the seed means exist.
3. **Framing of the new limitations.** The temporal and source-shift losses (section 7) are large. How strongly should §10 state them, and should the abstract mention them?
