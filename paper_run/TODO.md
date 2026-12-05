# Bitcoin paper · TODO

[[Paper plan]] · [[Task dashboard|Dashboard]]

Backlog for the paper. Copy an item into the day's note under `### Work` on the day you plan to do it, so the dashboard and rollover pick it up.

## Open in this note

```tasks
path includes {{query.file.path}}
not done
description regex matches /\S/
hide backlink
hide postpone button
```

## Experiments: no-future-data result (before submission)

The 0.862 ensemble (e_8_1) uses chain statistics counted to the chain tip. The fresh-address result needs every member on as-of statistics. Minimum option = the first five items.

- [ ] Mount the data drive and resume GINE on as-of statistics from epoch 23 (best val AP so far 0.828)
- [x] Check in the evolution log which members e_6_1 (AP 0.836, no future data) used: the v5 ensemble members plus the as-of tabular models (set v4a); e_8_3 = the same plus the as-of GINE (v_12_1) ✅ 2026-12-05
- [x] Train the tabular model on set v4a (chain degree as of the graph's own time): done, it is a member of e_6_1 ✅ 2026-12-05
- [ ] Decide on v5 (chain activity): compute an as-of version, or leave v5 out of the no-future ensemble
- [ ] Fit the stacker for e_8_3 on validation, set F0.5 and review-band thresholds, run the full test protocol, paired bootstrap against e_6_1
- [ ] Train SAGE+AE on as-of statistics (full option: both GNNs without future data)
- [ ] Two more seeds for each v8 network (GINE, SAGE+AE), for error bars
- [ ] Baseline: retrain the 2024 GINE (2 layers, width 16, max pooling) on split_v4 for a row in Table 10
- [ ] Baselines: logistic regression and random forest on graph-feature set v1
- [ ] Optional: false alarms by type of white (Table 16) for e_8_1 instead of e_4_0
- [ ] Optional: inference time per address
- [ ] Data figures from real graphs: example graphs (random white, exchange customer, Cerber, scam); graph size, year and time of day by class (needs the GEXF files or the cache)
- [ ] Decide on the dollar-amount features (docs/proposals/usd-amount-features.md)

## Review 2026-12-05

- [ ] Go through [[Review 2026-12-05]]: CHECK items need your input; ranked list of experiments reviewers will ask for

- [ ] Go through [[Review 2026-12-05 round 2]]: five new CHECK items (e_6_1 members, D1 epoch selection split, Real-CATS licence, Ransomwhere count, miner whites)

## Writing

- [x] Agree the paper structure ✅ 2026-12-05
- [x] Draft §2 Background ✅ 2026-12-05
- [x] Draft §1 Introduction ✅ 2026-12-05 → [[Paper#1 Introduction]]
- [x] Draft §5 Dataset ✅ 2026-12-05
- [x] Research related work: candidate list in [[References]] ✅ 2026-12-05
- [x] Draft §3 Related work and the gap table (Table 1) ✅ 2026-12-05
- [ ] Fill the TODOs in §3: Ransomwhere address count in Table 1, BABD-13 licence wording, missing venues/authors in [[References]]
- [x] Draft §4 Problem formulation and requirements ✅ 2026-12-05
- [x] Draft §6 Method ✅ 2026-12-05
- [ ] Confirm the three CHECK items left in §6.2 against the code (GINE ReLU/MLP, W_g width, class weights and reconstruction loss); SAGE+AE input resolved from the report
- [x] Figures 1–3 (representations, graph anatomy, test composition) in figures/ ✅ 2026-12-05
- [ ] Figure 4: model pipeline (graph → GNNs + tree models → stacker → flag/review/clear)
- [ ] Figure 5: shared GNN body with the GINE and SAGE+AE convolutions
- [x] Draft §7 Experimental setup ✅ 2026-12-05
- [x] Draft §8 Results, except the e_8_3 rows of 8.6 ✅ 2026-12-05
- [x] Draft §9 Discussion, §10 Limitations, §11 Conclusion ✅ 2026-12-05
- [ ] Abstract and keywords (last)
- [ ] Choose the target journal and get its LaTeX template
- [ ] Move the Markdown sections to LaTeX, one file per section
- [ ] Data and code availability statement (licences are in Table 3)
- [ ] Turn the notes-doc charts into Figures 6–10
- [ ] Count train and validation anomalies in split_v4 and replace the mock values in Table 4 of [[Paper#5 Dataset]]
- [x] Confirm the years of the block-sampled whites: 2013–2024 (two rounds, 88,904 + 112,541) ✅ 2026-12-05
- [ ] Complete the references marked TODO in [[References]]
