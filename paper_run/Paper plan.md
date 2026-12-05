# Paper plan: Bitcoin address anomaly detection

[[Paper]] · [[TODO]] · [[References]] · notes doc: https://claude.ai/artifact/55wnz7T8QAryX11qn8UvUB

**Working title:** Detecting anomalous Bitcoin addresses from transaction graphs: a leak-free dataset and a stacked GNN and gradient-boosting ensemble
**Target:** a Scopus-indexed journal, IMRaD layout (journal not chosen yet).
**Format:** Markdown now, LaTeX later. The whole draft is in [[Paper]]; each `##` section becomes one `\input{}` file. Superseded first drafts are in `drafts/`. Formulas in `$$ … $$`, citations as `[@key]` with keys from [[References]].
**Earlier version:** M. Cherepovskyi, *Bitcoin anomaly detection with Graph Neural Network* (Dec 2024). It is reused where it still holds; see the reuse map below.

## Structure

| # | Section | Content | Source | Status |
|---|---|---|---|---|
| — | Abstract, keywords | problem, data, method, headline numbers | write last | draft 0 |
| 1 | Introduction | motivation, why Bitcoin, the gap, contributions, outline | 2024 §1–2, notes §1 | draft 1 |
| 2 | Background | transactions and outputs (UTXO, change, fee, coinbase, block time) · addresses and wallets (fresh addresses, common-input ownership, CoinJoin) · services and illicit use | 2024 Fig. 1, general | draft 1 |
| 3 | Related work | 3.1 feature-based detection · 3.2 GNNs · 3.3 public datasets (Table 1) · 3.4 gaps | 2024 §2, reference review | draft 1 |
| 4 | Problem formulation and requirements | task definition, R1–R6 (Table 2) | notes §1, §2.3, §5 | draft 1 |
| 5 | Dataset | data from the chain, label sources (Table 3), address to graph, time of day, pipeline checks, split (Table 4) | 2024 §3.1, notes §2 | draft 1 |
| 6 | Method | 6.1 features (Tables 5–7) · 6.2 GNNs with equations · 6.3 tree models · 6.4 stacker and thresholds | 2024 §4, notes §3–4, report §3 | draft 1 |
| 7 | Experimental setup | protocol, training (Table 8), metrics (Table 9), bootstrap and seeds, checks on chain statistics | notes §4.5, §5, report §3.5, §4 | draft 1; baselines missing |
| 8 | Results | Tables 10–14, Figures 4–8 | notes §6, report §5, log | draft 1; 8.6 waits for e_8_3 |
| 9 | Discussion | data over architecture (Table 15), layer vs placement, false alarms by white type (Table 16), review band, unseen families | notes §2.4, report §5.7, §6, log | draft 1 |
| 10 | Limitations and threats to validity | future data, seeds, weak years and categories, labels, coverage and overlap, era | notes §7.1, report §6 | draft 1 |
| 11 | Conclusion and future work | | notes §7.2 | draft 1 |
| — | Data and code availability | | | placeholder |

## Requirements (draft for §3)

| ID | Requirement | Gap it answers | Design choice |
|---|---|---|---|
| R1 | No leakage between train, validation and test | random splits put graphs sharing transactions on both sides | transaction-connected groups stay together; Louvain cut for large groups; audit; no-overlap subset (§5.6) |
| R2 | No absolute time in the input | anomalies cluster in 2016–2017, so a model can learn "old means anomaly" | time of day only; era-neutral AP |
| R3 | Hard negatives among whites | without services and their customers, any busy address looks anomalous | 99,824 hard whites from Real-CATS, GraphSense, WatchYourBack |
| R4 | Low false-alarm operation | illicit activity is under 1% of on-chain volume; a false flag on a user is costly | F0.5 threshold, review band, recall at fixed false-alarm rate |
| R5 | Evaluation beyond dominant families | Cerber and Locky are a third of test anomalies and easy | per-family AP, macro family AP, AP without Cerber and Locky, family hold-out |
| R6 | No future information at prediction time | chain-wide statistics counted to the chain tip | as-of statistics (e_8_3, open) |

## Reuse map of the 2024 paper

| 2024 paper | Goes to | Change needed |
|---|---|---|
| §1 Introduction (Bitcoin, decentralization, anonymity risks) | §1 P1–P2 | language fixes, current figures added |
| §2 Bitcoin anomalies (pseudonymity, behavioral patterns) | §1 P3 | kept, shortened |
| §2 prior ML work (Pham and Lee; Hasan et al.) | §1 P4, then §3 | one sentence in §1, detail in §3 |
| §3.1 Dataset intro, Figure 1 | §2.1 (Figure 1a) | Figure 1 kept as the common representation, next to ours |
| §3.1 BitcoinHeist as foundation, white addresses | §5.2 | now one of eight sources |
| §3.1.1 Time labeling, Eq. (1) | §5.4 | kept; same four 6-hour UTC buckets |
| §3.1.2 Graph representation | §5.3 | address-only graph replaced by address + transaction graph |
| §3.1.3 Final dataset structure | §5.3 | label is per graph, not per node |
| §4 GINE formalism | §6.2 | 3 residual blocks, width 128, mean + max + target readout, graph features appended |
| §5 Results, confusion matrix, ROC | replaced | new results in §8 |

## Open decisions

- Target journal and template
- ~~Cite the 2024 paper~~: yes, as the author's diploma thesis [@cherepovskyi2024]
- Headline number: 0.862 (tip statistics) or the e_8_3 result (no future data)
