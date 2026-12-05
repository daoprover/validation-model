# Run plan v1 — fixes, new models and full re-validation

[[Paper]] · [[TODO]] · [[Claude Code prompt]] · [[Preparation report]]

**Where it runs.** Claude Code on the training machine: repository `validation-model`, branch `fix/dataset-processing` (last commit `c59bbd8`, everything after it uncommitted), graph cache and chain tables on the 3.6 TB HDD (`/mnt/mydrive`), one 12 GB GPU, bitcoind full node at block 975,359.
**What it produces.** Two reports — `Results report.md` (every number, with intervals, plus a ready edit list for the paper) and `Work report.md` (what was done, step by step, and how each step helps the paper) — and machine-readable files (§9).
**Status.** v1 after cross-validation by three independent reviewers (Fable, Opus, Sonnet); see [[Preparation report]].

---

## 0. Decisions fixed before any new test score is seen

These are written into `runs/DECISIONS.md` and committed before W2–W4 produce test numbers. The author may change them **before** the run starts, never after.

1. **Two named results, always both reported.**
   - *Retrospective result* (judging past addresses with today's chain): the e_8_1 family (tip statistics).
   - *Fresh-address result* (R6): the best **as-of ensemble** among e_8_3, e_8_4, e_8_5, e_8_6 (§W2), chosen **only** on group-aware 5-fold out-of-fold validation AP.
   - The abstract leads with the fresh-address result; the retrospective result is reported beside it.
2. **Headline numbers are seed means.** The headline AP/ROC AUC of each named result is the mean ± SD over seeds 42/43/44 (n = 3). The seed-averaged ensemble (mean member logits over seeds) is reported as a secondary row and may not replace the headline afterwards.
3. **Selection fallback.** If two candidates are not separated on out-of-fold validation (paired bootstrap 95% interval of the difference contains 0), they are called equivalent and the one with fewer members is kept.
4. **"Material" difference.** A change is material if the validation AP difference exceeds 0.003 (≈ the single-network seed SD). Retraining after the exact as-of pass (W2) happens only if the change is material on validation.
5. **Pre-registered primary comparisons** (all others are descriptive): fresh-address vs retrospective result; each as-of ensemble vs its tip mirror (pairing table in W2); 2024 GINE vs final ensemble; placement control vs per-node statistics.
6. **Stop rule.** If the re-validation harness changes any already-published headline number by more than rounding (e.g. AP 0.862 → not 0.862 ± 0.0005), stop new training and report first.

## 1. Ground rules

1. **Commit first, safely.** Before committing the work since `c59bbd8`: check `.gitignore`, file sizes and secrets; never commit data, checkpoints or caches; record checksums of the graph cache, chain tables and split files in `runs/CHECKSUMS.txt`; add a lock file of the environment. Tag the commit `paper-baseline-2026-12`.
2. **Frozen code for training.** All training runs from a git worktree checked out at the tag (`../vm-frozen`); development (harness, new scripts) happens in a second worktree and is committed before any run uses it. Every run records its commit hash.
3. **Frozen evaluation set.** `split_v4` (train 263,219 / validation 44,482 / test 43,800) is never changed. Hold-out and forward-in-time experiments are **restrictions** of split_v4 (graphs removed from training; subsets of the same test graphs scored), not new splits. Re-drawn splits (W3.5) are written to separate folders (`split_v4_r1…r3`), labelled secondary, and re-audited.
4. **Test is scored, never used to choose.** Epochs, hyperparameters, stacker weights, thresholds, members and "which variant" are chosen on validation. Stacker-level choices use group-aware 5-fold out-of-fold predictions on validation (folds by connected component).
5. **Everything stored.** For each model: per-graph validation and test **logits and scores**, joined to one shared metadata table (§1.6); config JSON, seed, commit, parameter count, wall time, checkpoint path, per-epoch validation curve. Nothing is reported that cannot be recomputed from these files.
6. **Graph metadata table** `runs/graph_meta.parquet` (built once in W1): graph_id, split, label, family, category, source(s) by the merge precedence rule, white_kind, year (same definition as the era-neutral metric), first/last block, component_id (transaction-connected component), louvain_id, assignment group_id, no_overlap flag, target_exposed flag, era weight, graph size.
7. **Run ids** `<kind>_<version>_s<seed>_<yyyymmdd>` (kind = gine, sage_ae, gcn, sage, gat, tab, ens, lr, rf). Existing ids (v_12_0, e_8_1 …) are kept as aliases in `runs/RUN_INDEX.csv`. New ensemble ids reserved: e_6_1b, e_8_3 … e_8_6, e_8_7/e_8_8 (seed ensembles).
8. **Run log and state.** Every run appends to `runs/RUNLOG.csv` (run_id, workstream, purpose, config, seed, commit, start, end, status, outputs), including failed and stopped runs. `runs/STATE.md` always says what is done, running, queued and blocked, so any new session can continue.
9. **Metrics** (taken from the existing evaluation code, same implementation for every model): AP; ROC AUC; era-neutral AP and ROC AUC; AP without Cerber and Locky; per-family AP and recall (families with ≥ 10 test graphs, macro family AP over the 36); per-category AP and recall; no-overlap AP (7,963 graphs); precision, recall and false-alarm rate at the F0.5 threshold; recall at the **10** false-alarm rates of the paper's Figure 7; precision at recall 0.3/0.5/0.7/0.9; anomalies found at 300 false alarms; recall by year; review band (τ_r = highest threshold with out-of-fold validation recall 0.9: review-tier size, share of whites, anomaly share); precision at an assumed base rate (curve over 0.1–5%); Brier score and a calibration table.
10. **Statistics.** (a) Paired bootstrap over test graphs, 1,000 resamples. (b) **Cluster bootstrap** over transaction-connected components of the test set (primary) and over Louvain communities (sensitivity); report the cluster-size distribution and the effective number of clusters; identical resample indices across models; intervals condition on the fitted stacker and thresholds (training variance is covered by seeds, not by the bootstrap). Both intervals for every comparison in the reports.

## 2. Infrastructure (step 0, before anything else)

1. **Preflight** `scripts/preflight.sh`: mount `/mnt/mydrive` and fix its `/etc/fstab` entry (the log records it missing, which broke bitcoind after reboots); bitcoind up and at block 975,359; cache and chain-table paths readable; free disk; GPU visible; environment matches the lock file.
2. **Checkpoint integrity** of GINE as-of `v_12_1` epoch 23: loads; holds optimizer, scheduler, early-stopping counter and RNG state; reproduces validation AP 0.828. If not: epoch 22; if neither, restart from scratch (+≈ 5 h) and log it.
3. **Queue runner as a systemd user unit** (`loginctl enable-linger`), consuming `runs/gpu_queue.txt`: one GNN job at a time, resumes the current job from its last checkpoint after a reboot, writes RUNLOG and STATE. Agents only append to the queue and read status. (The log records that jobs started with `nohup` died with the session and that systemd user units worked.)
4. **Resource limits.** CPU jobs run with `systemd-run --user -p MemoryMax=…`. Jobs are classed **disk-light** (tree models and evaluation on in-memory tables, bootstrap) — may run any time — or **disk-heavy** (chain passes through bitcoind, GEXF/cache passes, BitcoinHeist pass, GPU re-scoring) — queued in serial slots between GNN runs. Warm the page cache before each GNN run (training is I/O-bound: ≈ 35% iowait; warm cache 11–16 steps/s against 3.8 cold).
5. **Optional throughput win.** A multi-model training mode that trains several small networks in one process on the same batches (≈ 200k parameters each, 12 GB is ample). Allowed only for models that share a seed (e.g. GINE s43 + SAGE+AE s43), since the seed also fixes batch order. Consider a packed sequential copy of the cache (checksum-verified identical content) before the ≈ 12 queued GNN runs.
6. **Start the GINE as-of resume immediately** after commit, tag, preflight and checkpoint check — not after the W1 audit.

## 3. W1 — Inventory, code audit, facts and appendix (CPU, days 1–2)

Output: `reports/w1_facts.json` (one entry per question: answer, evidence file:line, confidence, the paper anchor or CHECK it closes), `reports/appendix_draft.md`, `runs/RUN_INDEX.csv`, `runs/graph_meta.parquet`.

0. **Inventory** of every run and ensemble cited in the paper (Tables 10–16 and text, including e_3_0, e_4_0, e_4_5, e_6_0, e_6_1, e_7_0, e_8_0, e_8_1, e_8_2, the `_s43`/`_s44` members, v_10_x, v_11_x, v_12_x): config present, checkpoint present, validation/test predictions present.
1. Commit and tag (rule 1.1); `graph_meta.parquet` (rule 1.6), including a per-address **source-membership table** and an **anomalies and whites by year × family × source × split** table.
2. **Model facts:** parameter counts of the final GINE and SAGE+AE (`sum(p.numel())`) and `print(model)`; GINE layer (ReLU inside the sum? MLP structure — BatchNorm? — widths, trainable ε); width of W_g and the head; loss (class-weight values and rule, NLL reduction — mean over batch or over Σw —, reconstruction term definition, λ).
3. **Stacker of e_8_1:** members, coefficients and intercept, which set-v5 tree model (plain or family-balanced) gets which weight; τ and τ_r values. Same for e_6_1, e_7_0, e_4_5.
4. **e_6_1 members:** one v4a tree model (`v_10_2`) in place of both v4 models (`v_10_0`, `v_10_1`)? → if yes, W2 builds e_6_1b.
5. **As-of node table:** read `build_node_chain_asof.py`; which of the four columns (count, rate, lifetime, receive share) actually differ from the tip table in `node_chain_asof_v1.npy`, and how rate and receive share are built. (Under "tip count × share of lifetime elapsed", rate is unchanged by construction and receive share cannot be adjusted.)
6. **Set v5 definitions:** are the v5 activity features aggregates of the same four per-node statistics? (Decides whether an as-of v5 — "v5a" — can be built from the exact as-of tables in W2.)
7. **100-counterparty cap:** random (seed?) or first 100; applied in GEXF or cache; target always kept.
8. **D1 strong family balancing:** which split chose the epoch by macro family AP?
9. **Data facts:** Table 4 anomaly counts (train/validation of split_v4); unique anomaly addresses in the merged label table (≈ 178,000?); Ransomwhere version used and its count (reconcile 11,178 / 4,565 / 10,454); source of the 7,679 miner whites and how they relate to the rule "coinbase and mining-pool outputs never sampled as white"; how many anomalies and whites come from Real-CATS and from the Conti tag pack (counts and tag-pack names only — licences and provenance are author questions).
10. **Split facts:** reuse the existing split_v4 audit (0 shared addresses, 0 shared transactions, 38 identical feature vectors); compute only what is missing — every test family also in train? target exposure (test target inside a training graph) on split_v4; verify that split_v4 stores group, component and Louvain ids.
11. **Open numbers:** hub-count test AP 0.839 or 0.840 (read the stored run); definition of the two larger graph variants of the "1.5 hops"/"2 hops" pilot.
12. **Appendix material:** definitions of all 115 graph-level features and v4a (formula, thresholds, log base, counterparty multiplicity, whether co-inputs enter v4/v5, "time to empty"); white sampling per block (count, input/output side, seed, pool detection); Louvain weights, resolution, seed, size bins, assignment rule, excluded graphs; graph year and era-neutral weight formula; as-of formula; the 36 families and the family → category map; tree grid points and the selected setting per member; ensemble member lists (all ids in item 0); the 10 false-alarm rates; bootstrap type.
13. **Cost check** of the re-split pipeline (re-pruning, graph-level features, chain-feature tables, no-overlap set) from cached artefacts → decides W3.5.

**Not answerable from the code** (listed in the reports as author/web actions): Real-CATS licence; Conti provenance and licence; BitcoinHeist licence wording; BABD-13 licence wording; BitMEX 336,000 source; Elliptic stablecoin-freeze figure source; Mohamad reference; data-release decision.

## 4. W5 (early part) — Evaluation harness and acceptance gate (CPU, days 1–2)

Built before any new model is scored; everything later uses it.

1. `evaluation/revalidate.py`: loads stored predictions (or re-scores checkpoints through the GPU queue when predictions are missing), joins `graph_meta`, computes every metric of rule 1.9 with both bootstraps (rule 1.10), writes `reports/results.json` and CSVs.
2. Group-aware 5-fold out-of-fold stacker on validation (rule 1.4) and a paired bootstrap on validation.
3. **Acceptance gate:** reproduce to rounding e_8_1 AP 0.862, ROC AUC 0.955, 3,859 flagged anomalies and 332 false alarms; e_6_1 AP 0.836; e_7_0 AP 0.848; GINE `v_12_0` AP 0.847. If any fails: stop and report (decision 0.6).

## 5. W2 — Fresh-address (as-of) track

1. **Resume** GINE as-of `v_12_1` (approximate as-of table) to early stop. [Tier 1]
2. **As-of validity check** [Tier 1, cheap]: score `v_12_1` with the rate and receive-share columns replaced by their means (no retraining); report what the as-of approximation actually changes (W1 item 5).
3. **Exact as-of pass** [Tier 2, disk-heavy slot, ≈ chain pass of a few hours]: one block-ordered pass with running per-address counters (count, receives, spends, first block), emitting each needed counterparty's values at each graph's end height, via the existing `node_chain_index.py` mapping. Builds exact as-of node statistics, exact v4a and — if W1 item 6 allows — exact v5a. Report the bias of the approximation by era. Re-score `v_12_1` on the exact table; retrain only if the change is material on validation (decision 0.4).
4. **SAGE+AE as-of** [Tier 2], trained once on the exact table (or on the approximate one, if the exact pass is cut — then say so).
5. **e_6_1b** [Tier 1, CPU]: if W1 item 4 shows one-for-two, train the family-balanced v4a twin (grid as `v_10_1`). Keep e_6_1 as published.
6. **v5a trees** [Tier 2, CPU]: plain and family-balanced, from exact as-of tables; otherwise exclude set v5 from the as-of ensembles and state why.
7. **As-of ensemble ladder** (stackers on validation; thresholds as in the paper) and its tip mirrors:

| As-of ensemble | Members | Tip mirror |
| --- | --- | --- |
| e_6_1 (as published) | S2 members + v4a tree model(s) | e_6_0 |
| e_6_1b | e_6_1 + family-balanced v4a twin | e_6_0 |
| e_8_3 | e_6_1b + GINE as-of | e_8_2 |
| e_8_4 | e_8_3 + SAGE+AE as-of | e_8_0 |
| e_8_5 | as-of GINE and SAGE+AE **replacing** the typed networks | e_8_1 |
| e_8_6 | e_8_5 + v5a trees (if built) | e_8_1 |

   Choose the fresh-address result on out-of-fold validation (decision 0.1). Report every row on validation and test, with both bootstraps, against its mirror and against e_6_1. Add single-model rows for GINE as-of and SAGE+AE as-of (AP, era-neutral, no-overlap) to Table 13.
8. **Seeds for the fresh-address result** [Tier 2, conditional]: if decision 0.1 selects an ensemble with as-of networks, train those networks with seeds 43 and 44.

## 6. W3 — Seeds and statistics

1. **Seeds 43/44 for GINE and SAGE+AE `v_12_0`** [Tier 2]. Rebuild e_8_1 per seed with the aligned `_s43`/`_s44` tree members (ids e_8_7, e_8_8), refitting stacker and thresholds per seed. Report n = 3 mean ± SD for each network and for e_8_1 (Table 11, S5), and the seed-averaged ensemble as a secondary row. Never cut half of a seed pair.
2. **Cluster bootstrap** is implemented in W5 (rule 1.10); W3 reports the cluster-size distribution and effective cluster count.
3. **Repeated group splits** [Tier 2/3, only if W1 item 13 costs it under ≈ 1 day]: three re-drawn splits in `split_v4_r1…r3`, same algorithm, re-pruned and re-audited, tree models on sets v1 and v3 (and v5 if cheap); report AP mean ± SD across splits. Ensemble re-splits are deferred (≈ 16 GPU h per split).

## 7. W4 — Baselines and controls

1. **2024 GINE baseline** [Tier 1], two variants, both trained with Table 8 settings (the thesis gives no optimiser or schedule, and the original code had known bugs, so "as published" means the published architecture and inputs):
   - (a) *thesis inputs:* 2 GINE layers, width 16, global max pooling; node features [average fee, average amount, max time label]; edge features [amount, fee, time-label embedding]; address-only graph projected on the fly from the cache (all input × output pairs of each transaction, capped, rule stated); no graph-level features.
   - (b) *thesis architecture on our inputs:* the same network on the typed graph with our final node and edge features.
   Same loss, early stopping on validation AP and F0.5 rule as the paper. Separates architecture from data and features.
2. **Simple baselines** [Tier 1, CPU]: logistic regression (standardised, L2, C by validation) and random forest (depth/trees by validation) on graph-level set v1 **and** on set v5.
3. **BitcoinHeist features** [Tier 1 partial / Tier 2 full]: Tier 1 — the subset computable from our graphs (income, neighbours), labelled a partial baseline. Tier 2 — the full six features (income, neighbours, weight, length, count, looped) with the published BitcoinHeist code over daily 24-hour windows 2013–2024 via a block-scan (not electrs, which takes ≈ 3 min per address), aggregated per target (mean and max over its days), year and day excluded; random forest and gradient boosting on split_v4.
4. **Table 16 and the review-band category table** for e_8_1 and for the fresh-address result [Tier 1, CPU]: false alarms by white kind; flag and flag + review recall by category.
5. **Placement control** [Tier 2] (the paper's abstract-level claim): (i) GINE retrained on node statistics shuffled within each graph; (ii) GINE with typed nodes and the readout given pooled summaries (mean and max by counterparty role) of exactly the same per-node statistics. Compare with GINE `v_12_0` on validation and test.
6. **Layer comparison on D4** [Tier 3]: GCN, GraphSAGE and GAT on the final body and node features, one seed each (GAT ≈ 3× training time).
7. **Elliptic++** [deferred unless cheap]: only if real addresses are available so our pipeline can run; temporal split only (the published split is positional); tree models; otherwise deferred with that reason.

## 8. W5 (main part) — Re-validation, generalisation and reports

1. **Number classes.** Every number in the `Paper.md` snapshot is classed: (a) recompute from stored predictions; (b) rerun a tabular ablation script on CPU (year-feature control, family hold-out of tree models, coarsening, hub, co-spend, reweighting); (c) GPU re-score through the queue (Table 12 perturbations — also on `v_12_1` —, Table 13); (d) other dataset/split (D1–D3, pilots): verify against stored `result.json`/logs only; (e) data counts from label and split tables; (f) literature, out of scope.
2. **Number diff** `reports/paper_number_diff.csv`: paragraph anchor (^x2, ^d6 …), paper value, recomputed value, class, source run, status (same / rounding / changed / verified from stored log / not recomputable). Claims that depend on numbers ("at least as good … in all twelve", "within 0.006 AP") are listed for re-check.
3. **Validation evidence** for test-guided choices: e_8_0 / e_8_1 / e_8_2, S1–S5, v4 vs v4a, every Table 14 decision — out-of-fold validation next to test, with the fallback rule (decision 0.3); "choices that validation does not support" reported plainly.
4. **Generalisation** [Tier 2, tree models; CPU], all as restrictions of split_v4:
   - *Forward-in-time.* Cut points fixed from the year × family × source table before any score. Test = split_v4 test graphs from the late period (strict variant: first transaction after the cut). Arm A = existing models; arm B = retrained on split_v4 train graphs with last transaction ≤ cut, validation = the latest pre-gap year; arm C = size-matched random training subset. Feature sets v1–v3 and v4a only (tip sets reported as a labelled leaky reference). Report per family, separately for families seen and unseen before the cut, and a rolling-origin variant. GINE on arm B is Tier 3.
   - *Leave-one-source-out.* Train on split_v4 train minus source X's anomalies (and co-labelled addresses, by the precedence rule); score source-X test anomalies against all test whites; compare with the full model on the same subset. Sources: Ransomwhere-exclusive (clean source test), WatchYourBack (labelled "source + family shift"), Real-CATS, Conti. Plus, from stored predictions with no retraining: all headline metrics with Real-CATS and Conti graphs excluded from test (evidence for the author's licence decision).
   - *Family hold-out of the final networks* [Tier 3]: GINE × 2 families (≈ 16 h), else deferred by name.
5. **Era probe:** predict graph year from each tabular feature set and from aggregated node statistics (tip vs as-of) (R² / accuracy); correlation of final scores with year among whites; AP within year strata for every headline model.
6. **Calibration and base rate:** Brier score, calibration table, precision against assumed base rate 0.1–5% for both named results.
7. **Evasion test** [Tier 2, CPU]: tree models with counterparty-degree features of test anomalies moved toward white medians; report the AP drop.
8. **Figures and costs:** `reports/figure_data/*.csv` for Figures 6–10 (both named results); real-data figures (export four example graphs — random white, exchange customer, Cerber, scam — and size, year and time-of-day distributions by class); inference time per address (feature extraction + scoring) for each model.
9. **Reports** (§9).

## 9. Reports and deliverables

`reports/Results report.md`
- Headline table (both named results, seed means ± SD, both bootstraps); W1 facts; all new and recomputed tables (Tables 4, 10–16 and new: baselines, as-of ladder, seeds, placement, generalisation, era, calibration).
- **Paper edit list:** paper anchor → current text → replacement, for every placeholder (Table 4 mock, Table 13 pending rows, ^x16, S5 seed row, Tables 8, 10, 16, CHECK comments).
- **CHECK closure table:** each CHECK → answer → ready-to-paste sentence.
- **Claims that must change** (abstract, conclusion, §8.6, limitations) and **contingency text** (e.g. if e_8_3 ≤ e_6_1; if the seed SD absorbs the e_8_1 gain; if the exact as-of pass removes the as-of gain).
- **Decisions needed** (headline confirmation, Real-CATS, Conti, release) with the evidence gathered for each.

`reports/Work report.md`
- Step by step, in execution order: the question, what was run (run ids, commit, wall time), the outcome, and **how it helps the paper** — which reviewer concern or CHECK item it closes and which paper sections/numbers change. Deviations from this plan with reasons; what was cut and why; what is still open.

Also: `reports/w1_facts.json`, `reports/results.json`, `reports/paper_number_diff.csv`, `reports/appendix_draft.md`, `reports/figure_data/`, `runs/RUNLOG.csv`, `runs/RUN_INDEX.csv`, `runs/DECISIONS.md`, `runs/STATE.md`. A hashed snapshot of `Paper.md` is placed in the repo at the start (`reports/paper_snapshot.md` + SHA-256) so the number diff refers to a fixed text. Copy `reports/` back into the vault folder `projects/bitcoin-paper/results/` when done.

## 10. Budget, order and cut list

| Tier | Items | GPU h (est.) |
| --- | --- | --- |
| 1 — needed for submission | preflight; W1; W5 harness + gate; W2.1, W2.2, W2.5, e_6_1b ensembles; W4.1 (a)+(b), W4.2, W4.3 partial, W4.4; W5 re-validation and reports | ≈ 20 (resume ≤ 5, two 2024-GINE variants ≤ 16, GPU re-scoring ≈ 2) |
| 2 — expected by reviewers | W2.3 exact pass, W2.4, W2.6–W2.8; W3.1 seeds; W4.3 full; W4.5 placement; W5 generalisation (trees), evasion | ≈ 80 (SAGE+AE as-of 9, tip seeds 36, as-of seeds 18 conditional, placement 18) |
| 3 — if time allows | W3.3 repeated splits; W4.6 layers; forward-in-time GINE; final-network family hold-out; Elliptic++ | ≈ 60+ |

Total ≈ 160 GPU hours ≈ 7–10 calendar days with restarts; multi-model packing (§2.5) can cut Tier 2–3 time by 2–4×.

**GPU queue order:** GINE as-of resume → 2024 GINE (a) → 2024 GINE (b) → *[disk slot: exact as-of pass]* → SAGE+AE as-of → GINE `v_12_0` s43, SAGE+AE s43 → GINE s44, SAGE+AE s44 → placement (i), (ii) → as-of seeds (if selected) → Tier 3.

**Cut order** (first to cut → last): Elliptic++ → GAT → GCN/GraphSAGE → final-network family hold-out → repeated splits → forward-in-time GINE → e_8_4 → as-of seeds → placement (ii) → tip seeds. Never cut half of a seed pair; never cut Tier 1.

## 11. Author gates

- **Before W2–W4 test scores:** confirm or change §0 (default as written).
- **Before Tier 2:** Real-CATS and Conti keep or drop, given W1 counts and the test-without-them evidence (dropping either changes the dataset and would invalidate the frozen-split re-validation).
- **Before reports are final:** data-release decision (ethics section).

## 12. Deferred, with reasons

- **Sealed second test set** (labels published after block 975,359): Tier 3 feasibility check only (count label additions since 15 Nov 2026 that are active before the end block); full evaluation deferred.
- **Dollar-amount features:** future work (proposal `docs/proposals/usd-amount-features.md`, not started).
- **Ensemble re-splits:** ≈ 16 GPU h per split.
- **Writing tasks** (Figures 4–5, LaTeX, journal choice, final abstract): done in the vault after the run, from the reports.
