# Run plan v1.1 (executed): v1 corrected against the real repository

Base: `paper_run/Run plan.md` (v1). This version applies the findings of the second cross-validation, which was run on the training machine on 2026-12-05.
- **Audits:** five read-only audits, one per workstream: `reports/xval/W1_findings.md` … `W5_findings.md`.
- **Cross-reviews:** `reports/xval/review_W1_on_W5.md`, `review_W5_on_W1.md`, `review_W2_on_W3.md`, `review_W3_on_W2.md`, `review_W2_on_W4.md`, `review_W4_on_W2.md`.

Everything in v1 that is not mentioned below stays as written. Changes are numbered **C1…C40** and referenced in the text as [Cn]. Items marked **GATE** wait for the author's answer (§11). Until an answer comes, the stated default is used only where it does not touch a test score.

State when this was written:
- step 0 is done: preflight passed, commit 531a763 with tag `paper-baseline-2026-12`, worktree `../vm-frozen`, queue unit `paper-queue`, DECISIONS committed in 80439c2, paper snapshot SHA-256 e24f885d…3b48;
- the v_12_1 checkpoint check passed (validation AP 0.8283 reproduced to 1e-7);
- the GINE as-of resume has been running since 23:07.

---

## A. Change log

### A.1 Facts that remove or reshape work

| # | Plan § | Change | Reason / evidence | Found by (confirmed by) |
| --- | --- | --- | --- | --- |
| C1 | W2.5, W1.4, ladder | **e_6_1b dropped.** e_6_1 already replaces *both* v4 trees with the v4a pair: v_10_2 (plain) and v_10_3 (family-balanced, same grid). e_8_3 is the existing config `models/ensemble/ensemble_v8_nc_asof.json`. | `ensemble_v7_f4a.json`, `ensemble_e_6_1.log`, stacker weights 0.468 / 0.385 in `e_6_1/result.json`; closes the CHECK at Paper.md:685 | W2 (W1, W5, W3, W4) |
| C2 | W2.7 | **Tip mirrors corrected.** e_8_2, e_8_0 and e_8_1 contain the set-v5 tree pair; e_8_3, e_8_4 and e_8_5 do not. So three of the four v1 mirrors differ by two members besides the as-of swap. Three new tip mirrors are built from e_6_0, on CPU only, since all member scores exist. Ids **e_9_3, e_9_4, e_9_5** avoid colliding with e_8_1 in `e_8_1*` globs. | member lists in `models/ensemble/ensemble_v8_nc*.json` | W2 (W3: ids) |
| C3 | W2.2 | **The mean-replace check is renamed a "reliance check", not a validity check.** As-of receive share equals tip for every node checked. Rate differs for only 1.8–3.5% of nodes. As-of count = tip rate × as-of age, so the network can recover the tip rate from count and lifetime. The as-of height is day-precision. `perturb_node_chain.py` cannot run as is: tip means are hard-coded, it is test-only, and it needs a `scores_test.npz` that v_12_1 lacks. The real validity check is the exact pass (W2.3). | `data/models/v8/build_node_chain_asof.py`; samples of `node_chain*_v1.npy` | W2 (W1, W3, W4) |
| C4 | W2.3, tiers | **Exact as-of pass moves up:** Tier 2, first disk slot after the meta pass. Without it the fresh-address result is only "approximately as-of" (C3). Cost: about 3 h of disk slot (the earlier full pass took 1 h 58 min, and it runs 2× slower next to a GNN, so never next to one), 12–17 GB RAM, about half a day to write. It reuses the v8_node_chain mapping (156.8M counterparty addresses), `block_scan._fetch_block` and the chain_degree/chain_span workers. The same pass yields exact v4a and exact v5a, because set v5's activity columns are per-role aggregates of the same per-address statistics. | W2 §2.3 | W2 (W3, W4) |
| C5 | W2.3 | Exact heights per graph come from the max transaction timestamp of each cached record. That is a read of all 351k records, about 0.5–1 h of disk slot, merged into the meta pass (C17). Re-scoring v_12_1 on the exact table uses a **separate output directory**; the same config would overwrite its cached scores. | W2, W3 review | W3 |
| C6 | W4.1 | **The 2024 code is in git.** `GraphGINConv`, commit `e0f4a38:models/gnn/gat/model.py`: 2 GINE layers, width 16, max pooling; Adam, lr 1e-4, weight decay 5e-4, 25 epochs, batch 32. v1's "the thesis gives no optimiser" is wrong. Known bugs: random node features (`train_gat.py:38`), and a `DiGraph` address projection that keeps only the last transaction of a repeated pair and adds the fee to both ends (`305b090:utils/graph.py:65,75,84`). We use the 2024 optimiser for the 2024 network and **do not reproduce the bugs**. | `git show e0f4a38` | W4 (W2) |
| C7 | W4.1 | Variant (b) = the literal 2024 class added as architecture `graph_gine_2024` (about 45 lines; 1,982 parameters on our inputs). Variant (a) needs an address-only projection and a thesis feature mode in `graph_cache.py`: 150–200 lines plus tests, 0.5–1 day, and a per-transaction pair cap (pairs reach 2,500 per transaction; the sampler budgets nodes, not edges). Queue order: (b) first, (a) after the ladder selection. | W4 §W4.1 | W4 (W4 review of W2) |
| C8 | W4.2 | `train_tabular.py` only does gradient boosting. Logistic regression and random forest are added (50–70 lines). Rows on set v1, set v5 **and v4a** (a leak-free row for the fresh-address comparison). | W4; W2 review | W4 (W2) |
| C9 | W4.3 | The BitcoinHeist CSV cannot be the feature source: no header, 2011–2018, matches 2,618 of 43,800 test graphs. Tier 1 partial: target income and receive degree from set v1, over the full history rather than daily windows, labelled as such. Tier 2 full: a new block-pass script, 2–3 dev days plus 5–15 h of disk slot, **separate** from the W2.3 pass (merging costs W2's critical path 2+ days and risks RAM; only the block-iterator module is shared). Getting the published code is a download (GATE). BitcoinHeist daily features are as-of by construction. | W4; W2/W4 reviews | W4 (W2) |
| C10 | W4.4 | Table 16 for e_8_1 can be computed now on CPU from stored scores. Random whites give 320 of 28,559 false alarms, exchange customers 12 of 7,737, every other kind 0, for 332 in total. The review-band category table is already in `e_8_1/result.json` (28.8% matches the paper). `hard_white_breakdown.py` / `origin_breakdown.py` hard-code e_4_0 and list HDD folders, so they are parameterised to read `graph_meta`. | W4 | W4 |
| C11 | W4.5 | Placement control on **tip** tables (paired with v_12_0). (i) The within-graph shuffle moves into `dataset/node_chain.py` as a seeded node-table transform (about 40 lines), with the same transform in train, validation and test. The same module also gets the W2.2 mean-replace transform. (ii) Default = GINE with typed nodes + graph-level set v5, JSON only (the round-1 reviewers' request). The "pooled summaries of exactly the same statistics" readout (ii′, 100–130 lines) is optional. Must be fixed before any W4.5 score (GATE). 12–20 GPU h. | W4 | W4 (W2) |
| C12 | §2.5, §10 | **Multi-model packing dropped.** It does not exist in code. It needs a rewrite of the training loop, so the runs would not use frozen code. Initialisation and dropout random streams would differ from standalone runs. Expected gain is about 30–35%, not 2–4×. | `train_gat.py:107-430` | W3 (W4, W2) |
| C13 | W3.1 | A seed config changes `meta.version`, `training.seed` and `testing.model_path` only. **`dataset.seed` stays 42**: it names the cache (`v1_fanout100_seed42`) and seeds the 100-counterparty sample that the node-chain index replays. All 21 aligned `_s43`/`_s44` **tip** tree members exist, so e_8_1_s43/_s44 need only ensemble JSONs. **v4a/v5a seed configs do not exist.** | `graph_cache.py:148,441`, `train_gat.py:53-60` | W3 (W2) |
| C14 | §1.10 | **No bootstrap code exists anywhere in the repo.** The paper's intervals came from a lost scratchpad script. The bootstrap (paired and cluster, shared draws, AP/AUC with `sample_weight`) is written in the W5 harness, Tier 1. | `grep -r bootstrap` | W3 (W1, W5) |
| C15 | §1.6, §1.10, §1.4 | **No group, component or Louvain ids are stored for split_v4**, and no validation years (only `data/models/v7/test_year_med.npy`). Components are rebuilt from the cache `index.pkl` (378 MB) by union-find, **within each split, on the transactions each graph actually kept**. A global union-find would join train graphs to test graphs through exactly the transactions pruning removed. Exact Louvain reproduction needs the 4,801 excluded graphs and networkx 3.6.1 vs the Nov 15 version, so it is optional. | `split_report.json` keys; `group_split.py` | W1, W3, W5 (all) |
| C16 | §1.10 | **Cluster unit (default; GATE because it changes rule 1.10).** Primary = within-split transaction components if the largest component holds < 20% of the split's graphs. Otherwise primary = recomputed split assignment groups (Louvain re-run, agreement with split_v4 reported), with the component interval reported next to it as "dominated by one cluster". Group-aware OOF folds use the same unit (StratifiedGroupKFold), with **one saved fold_id per validation graph shared by every candidate and mirror**. The largest component's share is the first number W1 hands over. **Measured (2026-12-05, `reports/w1_components.json`):** the largest component holds 16.1% of test graphs (7,045 of 43,800; effective number of components 38.5) and 20.8% of validation graphs (9,245 of 44,482; effective number 23.1). Validation fails the < 20% rule, and both splits are dominated by one cluster. **Revised default:** Louvain groups recomputed per split (dataset/split.py code, seed 42, max_group 100; 32,068 test / 31,430 validation groups, largest 0.23%, effective numbers 5,352 / 4,871) are the primary unit in **both** splits, for the folds and for the cluster bootstrap. Component intervals are reported beside them, labelled "dominated by one cluster". | W3 §cluster; W2 review; W1 measurement | W3 (W2, W5, W1) |
| C17 | W1, §2.4 | **Tree jobs are disk-heavy and touch cache_v4.** Every tabular run loads `index.pkl`, stats 351k cache files and rewrites `cache_v4/…/config.json` (`graph_cache.py:439-470`). One **meta pass** in a disk slot does it all once: build graph_meta, export the feature matrices of all sets to `/mnt/mydrive/validation-model/paper_run/features/`, read per-record max timestamps (C5), and run one counterparty pass for target exposure and validation no-overlap (same function as the stored test no-overlap). Cost 1.5–3 h. After it, no tree job reads cache_v4. The cache config.json is checked against CHECKSUMS before and after. | W1/W5 reviews | W5 (W1) |
| C18 | §4.3, decision 0.6 | **The gate uses the published protocol:** stratified 5-fold, `random_state` 42, member probabilities clipped at 1e-6 (`evaluation/ensemble.py:172-181`). Group-aware folds give new, separately labelled τ / τ_r and operating-point numbers. The stop rule compares like with like. The gate already reproduces from stored files: e_8_1 AP 0.86171 / AUC 0.95548 / 3,859 / 332 (τ 0.651134); e_6_1 0.83564; e_7_0 0.84761; GINE v_12_0 0.84724, both from stored ensemble scores and from refitting the stacker on member scores. The harness must reproduce this before any new model is scored. | W5 §gate | W5 (W1) |
| C19 | §1.9 | **Single-model rows use raw scores.** The 1e-6 clip ties 1,052 GINE test graphs and moves its AP from 0.84724 to 0.84712. Ensembles keep the published clip. Scores are stored as probabilities; logits = logit(clipped p). | W5 | W5 (W1) |
| C20 | §4.1 | The harness takes years from graph_meta and **fails on a missing scores file**. Running `cli ensemble`, `summarize_v8.py` or `perturb_node_chain.py` would otherwise silently read the HDD or re-score on the GPU. Every new network gets an explicit GPU scoring job in the queue. | W5 review of W1; W3 | W5 (W3) |
| C21 | §1.6 | graph_meta has no per-graph era weight; it depends on the evaluated subset and is computed per subset from the stored `era_bin`. Columns added: `raw_label`, `year_med`, `era_bin`, `component_id` (within split), `kept_tx_count`, `max_ts`, `source_set` (precedence), `white_kind`, `no_overlap`, `target_exposed`. | W1 review of W5 | W1 (W5) |
| C22 | §1.7 | **RUN_INDEX key = run directory path**, because bare ids collide (v_12_0, v_8_0 and v_4_0 exist for several model kinds). Seed ensembles are named `<base>_s43` / `_s44` (e.g. e_8_1_s43). | W1 | W1 (W3) |
| C23 | W3.3 | **Re-split cost: W1 is right, W3 is not.** Pruning reads each GEXF only up to its edge section. The real split_v4 build pruned about 68.6k graphs in about 78 min (`build_cache.log:945`). So about 3–3.5 h per split, about 2 h of it disk slot, for trees on sets v1 and v3. Re-splits must **not** write into cache_v4: they get a new cache root with hard-linked base records, their own `index.pkl` and copied feature pickles (new code). Stays Tier 3. Added as a Tier 2 zero-disk complement: tree models retrained on random 80% subsets of training groups (3–6 CPU h). | W1 review of W5 vs W3 §W3.3 | W1 (W3 agrees on the cache) |
| C24 | W5.1 (§8.1) | **Table 12 needs no GPU for the number check;** the stored `perturb_node_chain.json` files reproduce it. GPU re-scoring only for v_12_1 perturbations and if Table 12 gets intervals. In a 45-number sample, about 55% recompute from stored predictions and none needs the GPU. | W5 §8.1 | W5 |
| C25 | W5 §8.4 | **Leave-one-source-out.** Conti is **not a label source**: all 75 of its payment addresses are already in Ransomwhere (family Conti). It leaves the LOSO list and the licence gate; an optional exclusion row covers its 15 test graphs labelled `ransomwhereConti`. Real-CATS is large: 3,283 of 6,362 test anomalies and 7,737 test exchange-customer whites. `holdout.py` must be adapted: it scores train+valid+test and picks the threshold by F1, not F0.5. | `index/external_labels.py:314-325`; W5 §8.4 | W1 (W5) |
| C26 | W5 §8.4 | **Forward-in-time:** the tree trainer can only exclude families, so a restrict-by-graph-name option is added. Cut years are fixed now, before any score: **2020 and 2021** (2,465 / 1,440 late test anomalies). Arm B's validation = split_v4 validation graphs of the latest pre-gap year. v4a is labelled approximately as-of unless exact v4a exists. | W5 | W5 |
| C27 | §1.9 | **Figure 7 rates:** the coded 10 rates (0.05%–50%) are used (rule 1.9 needs a fixed list). Figure 7 can show a subset. | W5 | W5 |

### A.2 Clarifications of the pre-registered decisions (GATE: the author confirms or changes before W2–W4 test scores)

`runs/DECISIONS.md` is committed and is **not edited** here. These are proposed clarifications. If the author accepts them, they are appended to DECISIONS.md as "Clarifications agreed before any new test score", with the date.

| # | Decision | Proposed clarification | Reason |
| --- | --- | --- | --- |
| C28 | 0.3 | Two candidates are equivalent if the **cluster-bootstrap** 95% interval of their OOF-validation AP difference contains 0 **or** \|Δ\| ≤ 0.003. | OOF AP of ensembles varies 0.0019–0.0026 between seeds; an iid bootstrap is too narrow and favours bigger ensembles (W3). |
| C29 | 0.4 | "Material" is measured on the **single network's** validation AP (v_12_1 approximate vs exact table, same weights, then retrained). With n = 3 the SE of a single-network difference (about 0.004) exceeds 0.003, so 0.003 is a screening rule, not a significance claim. | W3 seed SD: networks about 0.005, ensembles about 0.0006. |
| C30 | 0.5 | "2024 GINE vs final ensemble" = vs **both** named results; primary = vs the fresh-address result. | W2 review of W4. |
| C31 | 0.5 | Placement control = (i) within-graph shuffle retrain + (ii) GINE + graph-level set v5. (ii′) pooled summaries is descriptive only. | Must be fixed before any W4.5 score (W4). |
| C32 | 0.2 | Seed means of the fresh-address result reseed **all members** (as-of networks + v4a/v5a trees s43/s44, as e_7_4/e_7_5 did); tree seeds cost CPU only. If the exact pass succeeds, every headline as-of network, seed 42 included, uses the exact table. | Decision 0.2 needs whole ensembles per seed (W2, W3). |
| C33 | 0.2 | Seed 42 has the highest validation AP in all 8 stored seed families with networks (ensembles +0.0027 to +0.0043 over the s43/s44 mean; on test −0.0004 to +0.0026). Validation comparisons are **paired by seed**; seed-42 validation numbers are labelled "seed 42". | W3 §6. |

### A.3 Order, budget and cut order

| # | Change | Reason |
| --- | --- | --- |
| C34 | **GPU budget revised:** Tier 1 ≈ 13–24 GPU h (v1: about 20); Tier 2 ≈ 90–110 GPU h (v1: about 80); Tier 3 ≈ 60+. Disk slots are separate queue items: meta pass 1.5–3 h, exact pass about 3 h, BitcoinHeist 5–15 h, re-splits about 6 h (Tier 3), cache content hash about 2 h. | Measured epoch times: GINE 9.1 h (46 epochs × 11.1 min), SAGE+AE 7.6 h (54 × 8.3 min), as-of GINE warm 8.2 min/epoch, cold 13–28 min (W2, W3). |
| C35 | **Cut order (GATE):** as-of seeds rank **equal to** tip seeds, both after placement (ii). v1 cut the as-of seeds before the tip seeds, which would leave the result that leads the abstract without the seed mean decision 0.2 requires. | W3 review of W2. |
| C36 | GINE as-of resume: at least 9 more epochs (early stop after epoch 31 at the earliest, 37 at most). Expected 3.5–4.5 GPU h warm; cold cache, bitcoind's catch-up sync and the audits made the first epoch about 30 min. | `history.jsonl`, patience 10, best epoch 21. |
| C37 | Memory: the exact pass (12–17 GB) and the optional Louvain re-run (8–16 GB) never overlap each other or a GNN run on the 30 GB machine. Disk-heavy CPU jobs run with `systemd-run --user -p MemoryMax=20G`. | W3 review of W2. |

### A.4 Code and provenance rules

| # | Change | Reason |
| --- | --- | --- |
| C38 | **Frozen code, incremental tags.** `vm-frozen` stays at `paper-baseline-2026-12` while the queue uses it. Post-tag code (harness, node-table transforms, `graph_gine_2024`, LR/RF, exact v4a/v5a feature keys, address projection, restrict-by-name) goes into **one dev commit per batch**, tagged `paper-run-2026-12-wN` and checked out as a new worktree `../vm-run-wN`. A tag is used only if the 115+ tests pass **and** a re-score identity check passes (v_12_0 GINE validation scores and v_10_0 tree scores identical to the stored ones). Every run records its worktree@commit (the queue runner does). JSON-only runs (seeds, W4.6 layers, W4.5(ii)) use the frozen tag. | W2, W4 reviews |
| C39 | `.gitignore` ignores `/data` and every `[Ss]cripts` folder. The v8 research scripts under `data/models` and the run scripts under `scripts/` are **force-added**. Without that the tag would not contain the v8 pipeline code. Scripts hard-code `cd /home/sempai/Projects/validation-model`, so queue jobs call the frozen tree's files by absolute path with the main repo as working directory. Imports were checked to resolve to the frozen tree. | step 0 |
| C40 | Root disk has 9 GB free. All new run outputs larger than about 50 MB go to `/mnt/mydrive/validation-model/paper_run/`. GNN run directories (checkpoints are a few MB) stay under `data/models/`. | preflight |

---

## B. Revised plan (only the parts that change; v1 text applies otherwise)

### §2 Infrastructure (done, with changes)
- 2.1 Preflight: `scripts/preflight.sh`, passed. bitcoind was syncing (977k → 979k): extra HDD load for a few hours, then negligible.
- 2.2 Checkpoint check: `scripts/check_checkpoint.py`, passed (`runs/checks/v_12_1_checkpoint.json`).
- 2.3 Queue runner: `scripts/queue_runner.py` as user unit `paper-queue` (enabled, linger on). A job interrupted by a reboot is re-run; GNN training resumes from `last.pt`.
- 2.5 Packing: dropped [C12]. Packed cache copy: optional, only if the author allows the free SSD (GATE, §11).

### §3 W1 (CPU, plus one meta-pass disk slot)
- Item 1 is done (step 0).
- Item 4 is answered [C1].
- Item 5 is answered [C3].
- Item 6 is answered: v5a can be built from exact tables [C4].
- Item 13 is answered [C23].
- Items 2, 3, 7–12 are answered in `reports/xval/W1_findings.md` §6 and moved into `reports/w1_facts.json` with evidence. Among them:
  - parameter counts GINE 182,789 / SAGE+AE 221,222;
  - the GINE MLP uses LayerNorm, not BatchNorm, with ReLU inside the sum;
  - the loss divides by the sum of class weights;
  - e_8_1 weights: GINE 0.2952, SAGE+AE 0.1764, plain v5 tree 0.3726; τ 0.6511, τ_r 0.1155;
  - the 100-counterparty cap is a seeded random sample at caching time, and the target is always kept;
  - the D1 balanced runs chose their epoch on validation;
  - hub-count AP is 0.8396 / 0.8391;
  - every test family appears in train.
- graph_meta: built in the **meta pass** [C17, C21, C15]. The first output is the largest-component share per split [C16].

### §4 W5 harness (CPU, Tier 1, before any new score)
`evaluation/revalidate.py` in a dev tag [C38]:
- stored scores only, raw scores for single models and clipped for ensembles [C19];
- years and groups from graph_meta, fails on a missing file [C20];
- every rule-1.9 metric, adding the missing ones: Brier score and calibration, per-category AP, recall by year, anomalies at 300 false alarms, base-rate curve;
- the bootstrap is new code [C14];
- the legacy gate [C18] plus group-OOF stacking with saved fold ids, OOF scores and member logits [C16].

Acceptance = the C18 numbers reproduced by the harness itself.

### §5 W2
- 2.1 Running.
- 2.2 Reliance check [C3]: mean-replace rate and receive share, jointly and separately, scored on validation and test with the node-table transform (C11 module).
- 2.3 Exact pass [C4, C5], Tier 2, first disk slot after the meta pass.
- 2.4 SAGE+AE as-of: new config `models/gnn/encoder/hyperparams_v8_nc_asof.json` (exact table if available).
- 2.5 Dropped [C1]. e_6_1x = e_6_1 with the exact v4a pair (if C4 runs).
- 2.6 v5a trees from the exact pass.
- 2.7 Ladder: W2 table with mirrors e_9_3/e_9_4/e_9_5 [C2]. Selection on group-OOF validation [C16, C28].
- 2.8 As-of seeds [C32, C35].

| As-of ensemble | Members (n) | Tip mirror (n) |
| --- | --- | --- |
| e_6_1 (as published) | T + v4a pair (7) | e_6_0 (7) |
| e_6_1x (if exact pass) | T + exact v4a pair (7) | e_6_0 (7) |
| e_8_3 | e_6_1(x) + GINE as-of (8) | e_9_3 = e_6_0 + GINE nc (8) |
| e_8_4 | e_8_3 + SAGE+AE as-of (9) | e_9_4 = e_6_0 + GINE nc + SAGE+AE nc (9) |
| e_8_5 | e_6_1(x), f3 GNNs replaced by both as-of GNNs (7) | e_9_5 = e_6_0, f3 GNNs replaced by both nc GNNs (7) |
| e_7_0a (if v5a) | e_6_1x + v5a pair (9) | e_7_0 (9) |
| e_8_6 (if v5a) | e_8_5 + v5a pair (9) | e_8_1 (9) |

(T = the S2 members common to e_6_0 and e_6_1. The fresh-address result is chosen among e_8_3 … e_8_6 by decision 0.1.)

### §6 W3
- 3.1 as in v1, with [C13, C33]. GINE s43/s44 + SAGE+AE s43/s44 from JSON on the frozen tag. Ensembles e_8_1_s43/_s44 [C22] plus the seed-averaged secondary row (small new script).
- 3.2 Cluster bootstrap [C14, C16].
- 3.3 Tier 3 [C23], plus the Tier 2 group-subsampled trees.

### §7 W4
- 4.1 [C6, C7]
- 4.2 [C8]
- 4.3 [C9]
- 4.4 [C10]: done early on CPU, then repeated for the fresh-address result.
- 4.5 [C11, C31]
- 4.6 configs only, 32–45 GPU h, Tier 3.
- 4.7 Elliptic++: no local copy, deferred unless the author approves a download.

### §8 W5 main
As in v1, with [C24, C25, C26, C27]. Additions to the number diff (already established):

| Paper text | Finding |
| --- | --- |
| Table 4 / ^d1 / ^q2 / ^d6, "51,077 anomaly / 14.5%" | 55,077 (15.7%); 14.5% is the test share |
| §6.2 loss formula | divides by Σw, not B |
| Same section | LayerNorm, not BatchNorm |
| "1.5 hops" | per-node chain context, not a larger graph: AP 0.686 vs 0.701 |
| Train vs test "matching graph-size distributions" | median file size 66 kB vs 30 kB |
| ^x7 "+0.07 / +0.06" | holds against the v5 tree model and GINE, not "both networks" |
| e_8_1 selection | validation prefers e_8_0 (0.8664 vs 0.8651); e_8_1 survives only through decision 0.3 |
| Table 14 "era-balanced +0.003"; ^x14 71% / −0.21 as-of figures; the 2020–2022 white false-alarm rates | sources not found |

### §10 Queue order (revised)

**GPU / disk-slot queue (serial):**
1. GINE as-of resume (running)
2. *disk slot:* meta pass [C17]
3. GPU: score v_12_1 on validation and test (raw scores) + W2.2 reliance check
4. GPU: 2024 GINE (b), while the exact-pass script is written
5. *disk slot:* exact as-of pass (no GNN alongside)
6. GPU: re-score v_12_1 on the exact table → decision 0.4 → GINE exact retrain (v_12_2) if material
7. GPU: SAGE+AE as-of
8. GPU: 2024 GINE (a)
9. CPU: ladder + selection
10. GPU: GINE s43, SAGE+AE s43, GINE s44, SAGE+AE s44 (tip)
11. GPU: as-of seeds of the selected networks
12. GPU: placement (i), (ii)
13. *disk slot:* BitcoinHeist full (after approval and CSV validation)
14. Tier 3

**CPU at any time (from the export; no queue):** harness, W4.2, W4.4, Table 16, generalisation trees, evasion, era probe, calibration, figure data.

**Cut order** (first to cut → last): Elliptic++ → GAT → GCN/GraphSAGE → final-network family hold-out → repeated splits → forward-in-time GINE → e_8_4 → placement (ii′) → placement (ii) → {tip seeds = as-of seeds} [C35, GATE]. Never cut Tier 1 or half of a seed pair.

### §11 Gates (state)

**Answered 2026-12-05 by the author: "Accept all defaults".** Recorded in `runs/DECISIONS.md` (clarifications section). Outcomes:
- §0 confirmed with C28–C33; cluster unit = Louvain per split (C16 revised); cut order C35.
- Real-CATS: **kept** for research use (licence wording stays an author item for the paper's data statement).
- Conti: its Table 3 row is dropped (it adds no labels).
- Downloads: none. BitcoinHeist features are **re-implemented** and validated against `data/BitcoinHeistData.csv`; Elliptic++ is deferred.
- 2024 GINE: the literal 2024 network (`graph_gine_2024`) and the 2024 optimiser; the 2024 bugs are not reproduced; pair cap 100 per transaction, target pairs always kept; thesis feature definitions are derived from the 2024 code and stated in the appendix.
- SSD `sdb1`: not used; the cache stays on the HDD. This can be reopened by the author.
- Data release: still open, due before the final reports.

Gate list as proposed:
- Before W2–W4 test scores: confirm §0 plus clarifications C28–C33, cluster unit C16, cut order C35.
- Before Tier 2: Real-CATS keep or drop (3,283 of 6,362 test anomalies and 7,737 test whites; the "test without Real-CATS" metrics come from the harness). Conti is not a label source [C25]; drop its Table 3 row.
- Before reports are final: the data-release decision.
- New:
  - downloads (published BitcoinHeist code; Elliptic++);
  - 2024 thesis feature definitions and pair cap [C7];
  - use of the unmounted 931 GB SSD `sdb1` for a cache copy (training is I/O-bound: cold 1.5–3.8 steps/s, warm 11–16).
