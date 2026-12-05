# W5 audit — harness, acceptance gate, re-validation, generalisation, reports (plan §4, §8, §9; rules 1.4, 1.9)

Auditor: W5. Read-only. All recomputations below ran on CPU from stored npz/json in < 1 s each (scripts in the
session scratchpad: `gate.py`, `paper_nums.py`; nothing written to the repo except this file).

## 1. Summary

- **Acceptance gate (§4.3): passes today, bit-exact, from stored files.** e_8_1 AP 0.86171 / ROC AUC 0.95548 /
  3,859 flagged anomalies / 332 false alarms, e_6_1 AP 0.83564, e_7_0 AP 0.84761, GINE v_12_0 AP 0.84724 all
  reproduce, both from the stored ensemble `scores_test.npz` and by refitting the stacker from the stored member
  `scores_{valid,test}.npz` (max |score difference| = 0.0, same τ, same coefficients). Era-neutral, no-overlap,
  AP without Cerber/Locky and macro family AP also reproduce.
- **Plan needs changes (no infeasible core):** (i) the gate and stop rule 0.6 must be defined on the *legacy*
  protocol (stratified 5-fold OOF, `random_state=42`, clipped logits); the group-aware OOF of rule 1.4 changes τ and
  τ_r by design, so 3,859 / 332 / 0.921 / 0.607 would move and trip the stop rule spuriously. (ii) Group ids
  (component, Louvain) are **not stored anywhere**; they must be rebuilt (W1) before group-OOF and the cluster
  bootstrap exist. (iii) Validation/train years are not stored (only test years). (iv) No bootstrap, Brier,
  calibration, per-category AP, recall-by-year, anomalies-at-k-false-alarms or base-rate code exists in the repo.
- **W2.5 / e_6_1b is unnecessary:** e_6_1 already has *both* v4a trees (v_10_2 plain, v_10_3 family-balanced) in place
  of both v4 trees.
- **§8.4:** forward-in-time and leave-one-source-out are feasible with the tabular trainer, but need a small trainer
  change (train/valid restriction by graph name) and an adapted hold-out evaluator; Conti leave-one-out is
  statistically empty (15 test graphs) and should become an exclusion-only check.
- **Data facts found on the way (for W1):** Paper ^d1 / Table 4 totals are wrong: split_v4 holds **55,077 anomalies /
  296,424 whites** (15.7%), not 51,077 / 300,424; train 42,031 (16.0%), validation 6,684 (15.0%), test 6,362 (14.5%).
- **Validation evidence (§8.3) will contradict one published choice:** stratified-OOF validation AP prefers e_8_0
  (0.8664) over e_8_1 (0.8651) and e_8_2 (0.8651); e_8_1 survives only via decision 0.3 (fewer members) if not separated.
- W5 is CPU-cheap: harness ≈ 1 day of agent work + < 2 CPU-h compute; all of W5 main ≈ 20–30 wall-h of CPU plus
  ≈ 4–6 h of disk slots and ≈ 1–2 GPU-h. Its critical path is W1's `graph_meta` (years, group ids), not compute.

## 2. Plan items that are wrong or infeasible as written

**2.1 §4.3 gate + §0.6 stop rule vs §4.2 / rule 1.4 (group-aware OOF).**
Problem: the published τ (0.651134) and τ_r (0.115484) come from `StratifiedKFold(n_splits=5, shuffle=True,
random_state=42)` OOF on validation (evaluation/ensemble.py:172-179); the test scores come from the stacker refit on
all validation (ensemble.py:180-181). Group-aware folds leave test AP/AUC unchanged (same final fit) but change τ, τ_r
and therefore 3,859 / 332 / precision 0.921 / recall 0.607 / review-band numbers. Under 0.6 as written this is a
"changed headline number" → spurious stop.
Replacement text for §4.3: "The gate is run with the legacy protocol of `evaluation/ensemble.py` (stratified 5-fold
OOF, random_state 42, logits clipped at 1e-6, LR C=1 on all validation). Group-aware OOF thresholds (rule 1.4) are a
new protocol, reported as separate rows ('τ from group-OOF'); decision 0.6 applies only to the legacy-protocol
recomputation." Add to §0.6: "Threshold-dependent numbers recomputed under the new protocol are reported, not gated."

**2.2 §1.4 / §4.2 "folds by connected component": the ids do not exist.**
Evidence: split_report.json holds only seed, max_group, counts (train/valid/test/excluded = 263,219/44,482/43,800/4,801),
per-split size buckets and family counts (dataset/split.py:393-433); prune.pkl holds only pruned transaction keys per
train graph (split.py:405-407). No component, Louvain or assignment-group id is persisted.
Change: W1 must rebuild (a) transaction-connected components from the per-graph transaction keys in the cache index
`/mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42/index.pkl` (378 MB; `meta["transactions"]`, read as in
split.py:440-448) — union-find, minutes of CPU, one HDD read; (b) Louvain/assignment groups by re-running
`_louvain_groups(transaction_sets, seed=42, max_group=100)` (split.py:111-136) and verifying that the re-derived
partition reproduces 263,219/44,482/43,800 and the 4,801 excluded graphs. Note that validation graphs from different
Louvain groups can still share transactions *with each other* (only val–test and train–eval sharing was removed,
split.py:276-291), so OOF folds must use components computed **within validation**; if one validation component is
very large, fall back to Louvain groups and report it. Use `StratifiedGroupKFold`; to stabilise selection among
e_8_3–e_8_6 (expected validation differences ~0.001), use 5 repeats of the group 5-fold (LR fits take ~0.2 s).

**2.3 §4.2 "paired bootstrap on validation".** Specify cluster (component) bootstrap on validation as well, with the
same component ids, otherwise decision 0.3 uses a weaker interval than rule 1.10 requires for test.

**2.4 §4.1 "loads stored predictions (or re-scores …)".** `member_scores` (ensemble.py:48-82) silently re-scores a
member through the graph cache when its npz is missing, and `split_years` (ensemble.py:137-149) reads the cache and
`tabular_v1.pkl` on the HDD for every ensemble run (also inside summarize_v8.py:65 and perturb_node_chain.py:125).
Change: the harness must (a) fail on a missing npz and enqueue the re-score explicitly, (b) take years from
`graph_meta`, never from `split_years`. Same warning applies to W2 ensemble runs (`run_ensemble` calls `split_years`
unless `"time_matched": false`).

**2.5 Rule 1.9 "recall at the 10 false-alarm rates of Figure 7".** The 10 rates exist only in
report/paper_notes_data.py:69: 0.05%, 0.1%, 0.2%, 0.5%, 1%, 2%, 5%, 10%, 20%, 50%. Paper ^x4 figure comment says
"0.1% to 5%" (7 of them). Replacement: name the 10 rates explicitly in rule 1.9 and let the author choose the plotted
range. Recomputed e_8_1 recall at these rates: 0.445, 0.480, 0.505, 0.566, 0.617, 0.688, 0.791, 0.866, 0.931, 0.988.

**2.6 Rule 1.6 "year (same definition as the era-neutral metric)" is ambiguous.** Era-neutral weights use bins of
`year_med` (median transaction year, models/tabular/features.py:94) with 2009–2012 merged and 2023–2024 merged
(evaluation/time_match.py:15). The paper's recall-by-year (^x8) uses `floor(year_med)` with 2023 and 2024 separate
(reproduced: 2,109 anomalies in 2016+2017, recall 0.978 / 0.951, 2018–2024 0.312–0.607). Replacement: store both
`year = floor(year_med)` and `era_bin` (time_match bins) and say which one each metric uses.

**2.7 §5.5 (W2.5) e_6_1b and the W1 item 4 premise.** models/ensemble/ensemble_v7_f4a.json = 5 S2 members +
`tabular_f4a` (v_10_2) + `tabular_f4a_fb` (v_10_3); stacker weights 0.468 / 0.385. Two-for-two, not one-for-two.
Change: drop e_6_1b; e_8_3 = e_6_1 + GINE as-of, which is exactly the existing config
models/ensemble/ensemble_v8_nc_asof.json (8 members, keeps the typed f3 GNNs; mirror e_8_2).

**2.8 §8.1 class (c) "GPU re-score Table 12 … Table 13".** The stored perturbation results
(data/models/v8/{gine,sage_autoencoder}/v_12_0/perturb_node_chain.json, 11 variants each incl. `asof`) contain test
AP/AUC/era-neutral/no-overlap but **no per-graph scores**, so they verify the number diff without GPU, but bootstrap
intervals need a re-score. Change: "(c) is verified from the stored JSON; re-scoring (≈ 1 GPU-h + disk-heavy slot)
only for v_12_1 and only if intervals are required for Table 12." (The `exact` variant reproduces stored scores to
1.1e-6, so the perturbation script is trustworthy.)

**2.9 §8.4 leave-one-source-out: sources as written.**
- Per-graph source = label prefix after merge precedence (evaluation/families.py:18-30). Test anomalies by prefix:
  realcats 3,283, princeton 1,931, wyb 632, ransomwhere 191, montreal 151, graphsense 112, padua 47, sanction 12,
  ofac 3 (from split_report.json families). No graph carries the `conti` prefix.
- **Conti:** 15 test / 72 train graphs labelled `ransomwhereConti`; of the 741 addresses in data/external/conti/*.csv,
  13 are test graphs and 10 validation graphs (labels ransomwhereConti / ransomwhereUnlabeled / realcatsRansomware).
  AP on ≤ 15 positives is noise. Replace "Conti" in the LOSO list by "exclusion-only: all headline metrics with
  Conti-table addresses removed from test".
- **Real-CATS** also supplies 7,737 test whites (exchange customers; hard_whites_v3.json `source: realcats`); "Real-CATS
  excluded from test" must remove both the 3,283 anomalies and these whites, and report both variants.
- Co-labelled addresses: membership in more than one source is not stored (label tables keep one label; e.g.
  extra_labels_v3.json `skipped.already_labeled 14,077`, `duplicate 9,945`); W1 must join the raw tables
  (ransomwhere.json, realcats/CB.tsv, conti CSVs, watchyourback_2026-11-15/, graphsense_*) on address.
- Evaluator: evaluation/holdout.py scores held-out graphs from train+valid+test (holdout.py:76-81) and picks the
  threshold by max F1 (holdout.py:7, :72), while the plan wants test-only source-X anomalies vs all test whites and
  F0.5. Needs an adapted evaluator (small).

**2.10 §8.4 forward-in-time: v4a is not post-cut-clean.** v4a = tip count scaled by the counterparty's lifetime share
(Paper ^m5; data/models/v7 chain_asof) uses tip counts and last blocks that can lie after the cut. Replace "Feature sets
v1–v3 and v4a only" by "v1–v3 (clean) and v4a (approximate, labelled; exact v4a if W2.3 runs), tip sets as leaky
reference". The trainer has only `training.exclude_families` (models/tabular/train_tabular.py:79-83); arms B/C and the
rolling origin need a new `training.include_names` (or year-window) option for train and valid. Set v2 exists
(`tabular_v2.pkl`, 521 MB).

**2.11 §2.4 "tree models … disk-light".** Every `train_tabular` builds `cached_dataset` for all three splits, which
stats every GEXF (cache key = stem, size, mtime; dataset/graph_cache.py:314) and loads 0.4–0.6 GB feature pickles from
the cache dir on the HDD (tabular_v1/v2/v3.pkl = 399/521/621 MB) plus 112–134 MB chain npz. That is HDD traffic next to
a GNN. Change: one disk-slot job exports per-split feature matrices (v1, v2, v3, chain cd_/ca_/cs_ columns), graph
names, raw labels and year_first/med/last to a compact npz/parquet (≈ 0.6–1 GB; /mnt/mydrive or tmpfs, root has 9 GB);
all W4.2 / W5 tree work then reads only that file and is genuinely disk-light.

**2.12 §8.8 real-data figures.** Size and year distributions come from `graph_meta`; a time-of-day distribution by
class needs the edge time labels of every graph (full cache pass, disk-heavy, hours cold). Replace with a stratified
sample (e.g. 5,000 graphs per class, ~10 min in a disk slot). "Inference time per address" must state its scope: the
dataset was built by block scans, not per-address lookups; per-address graph retrieval needs an address index
(electrs, plan W4.3 quotes ≈ 3 min/address) plus maintained tip tables for 156.8M counterparties. Propose: report
(i) feature extraction + scoring from a GEXF/cached graph (CPU, and GPU in a queue slot) and (ii) graph retrieval
measured on ~20 addresses separately.

**2.13 §8.3 validation evidence: expect a contradiction.** Stratified-OOF validation AP (stored and recomputed):
e_8_0 0.86644, e_8_1 0.86511, e_8_2 0.86512, e_7_0 0.85135, e_6_1 0.84190, e_4_5 0.82697. Validation prefers e_8_0
(11 members). Add to §8.3: "If e_8_0 vs e_8_1 is not separated on (group) OOF validation, decision 0.3 keeps e_8_1
(9 members) — state this explicitly in the paper; if separated, the published choice of e_8_1 is a 'choice validation
does not support'."

**2.14 Single-model rows: raw vs clipped scores.** Member metrics inside result.json are computed after the 1e-6 logit
clip (ensemble.py:85-87, :186-190); for GINE v_12_0 this ties 1,052 graphs and gives AP 0.84712 instead of 0.84724
(raw). Both round to 0.847, but the harness must compute single-model rows from raw scores and keep the clip only
inside the stacker (gate parity).

## 3. Missing files, predictions or code

Metric inventory against rule 1.9 (✓ exists, ✗ must be written):

| Metric | Status | Where / how |
| --- | --- | --- |
| AP, ROC AUC, precision at recall 0.3/0.5/0.7/0.9, P/R/F at τ | ✓ | evaluation/ensemble.py:90-101, models/gnn/gat/threshold.py `_rates` |
| Era-neutral AP / AUC | ✓ code, ✗ data | time_match.py:18-41; years: test only, data/models/v7/test_year_med.npy (43,800, no names, member-score order — verified: reproduces stored TM AP of 6 ensembles exactly); validation/train years ✗ (only inside tabular_v1.pkl on HDD) |
| AP without Cerber/Locky, per-family AP + recall, macro over 36 | ✓ | families.py:123-161 (`min_count=10` → 36 families, confirmed) |
| Per-category recall (flag, flag+review) | ✓ | ensemble.py:113-134 (`review_band.by_category`) |
| Per-category AP | ✗ | trivial from `category_of` (families.py:44-67); ad-hoc versions exist only in v7 ablation JSONs |
| No-overlap AP (7,963) | ✓ | summarize_v8.py:46-52 + data/models/v7/test_shared_with_train.npz (written by data/models/v7/no_overlap_chain_activity.py:31-39); test only |
| False-alarm rate at τ | ✓ | families.py:159 |
| Recall at 10 FARs | ✓ (report/ only) | report/paper_notes_data.py:68-70 → move into evaluation/ |
| Anomalies found at 300 false alarms | ✗ | 3 lines (reproduced 3,809 vs 3,648) |
| Recall by year | ✗ | headroom script was in a scratchpad (memory note), lost |
| Review band τ_r (OOF recall 0.9), tier sizes, white share, anomaly share | ✓ | ensemble.py:176-179, 206-209 (stratified OOF) |
| Precision at assumed base rate 0.1–5% | ✗ | formula only (Paper ^x6b) |
| Brier score, calibration table | ✗ | none in repo (grep: no `brier`, `calibration_curve`) |
| Paired bootstrap | ✗ | **no bootstrap code anywhere** (grep over evaluation/, models/, data/models/, report/, scripts/); published intervals came from scratchpad scripts. From stored scores I reproduce e_8_1 − e_7_0 = +0.0141 [0.0120, 0.0161] (1,000 resamples) |
| Cluster bootstrap (components / Louvain) | ✗ | needs ids (§2.2) |
| Group-aware OOF stacker | ✗ | ensemble.py:173 uses StratifiedKFold; no StratifiedGroupKFold anywhere |
| Seed mean ± SD | ✗ (trivial) | Table 11 reproduces with SD ddof=1 (S1 0.8241±0.0015, S2 0.8243±0.0006, S3 0.8420±0.0006, S4 0.8479±0.0006) |

Where the metadata comes from today:
- **families:** label prefix stripped (families.py:33-41); **categories:** families.py:44-67 + `index.external_labels`
  (REALCATS_CATEGORIES, GRAPHSENSE_PACKS, GRAPHSENSE_V3_FAMILIES).
- **white_kind:** data/external/hard_whites_v3.json `white_category` (99,824 rows: exchange_customer 85,426, miner 7,679,
  exchange 3,244, lightning 3,000, wallet_service 249, service 139, gambling 76, donation 11); every white not in it =
  random/block-sampled (data/models/audit/hard_white_breakdown.py:11-13).
- **no-overlap:** test_shared_with_train.npz (shared counterparty rows with train, from v7_counterparties hashes).
- **era weights:** time_match.py with `year_med`; **groups:** none stored (§2.2); **source:** prefix only (§2.9).
- **target_exposed** (rule 1.6): not stored for split_v4 (data/models/audit/test_exposure_flags.npz has 34,523 rows =
  split_v3); needs the train-side counterparty hashes (v7_counterparties on HDD) — W1.

Stored predictions: every member of e_2_0, e_3_0–2, e_4_0–7, e_6_0–9, e_7_0–6, e_8_0–2 has `scores_valid.npz` and
`scores_test.npz` (checked all 37 configs in models/ensemble/). Missing: v_12_1 (no scores; W2), e_8_3 (not run),
e_1_0 and e_5_0 members (old configs; D1–D3 / label-expansion runs → class d/b). Ensemble dirs store only test
scores + stacker.pkl, **not** validation OOF scores — the harness must regenerate them (deterministic, verified).

Code to write: evaluation/revalidate.py (+ a metrics module), bootstrap (paired + cluster, shared index matrix),
group-OOF stacker, the ✗ metrics above, train_tabular include-by-name option, LOSO evaluator variant of holdout.py,
feature-matrix export (§2.11), forward-in-time driver, era probe, evasion driver, figure-data export (port of
paper_notes_data.py).

## 4. Revised time estimates

| Item | GPU h | CPU (wall h, 12 cores) | Disk slot h | Basis |
| --- | --- | --- | --- | --- |
| Harness code + tests (§4.1–4.2) | 0 | agent ≈ 6–8 h, compute < 0.5 | 0 | refit of any ensemble 0.2–0.6 s (measured); metrics per model ≈ 1 s |
| Gate (§4.3) | 0 | < 0.1 | 0 | done in this audit, bit-exact |
| Bootstraps, all rows (~40 models × 2 types × 1,000) | 0 | 1–3 | 0 | AP+AUC+TM+no-overlap ≈ 40 ms/resample; per-family adds ≈ 0.2 s/resample for headline rows only |
| Group ids for graph_meta (W1, prerequisite) | 0 | 0.5–3 (Louvain in networkx, RAM 5–10 GB, not verified) | 0.3 (index.pkl 378 MB) | split.py:111-136 |
| Feature-matrix export (§2.11) | 0 | 0.3 | 0.5–1 | ≈ 1.6 GB of pickles/npz + 351k stats |
| Number diff §8.1–8.2 (≈ 450 result numbers) | 0 | < 1 compute; agent ≈ 1 day | 0 | classes below |
| Class (b) reruns, if required beyond stored JSON | 0 | 4–6 (headline checks only) / 10–15 (all) | 0 after export | 8-setting grid ≈ 3–4 min per tree model (train_tabular_v_11_0.log: 182 s + load) |
| Class (c) re-score (Table 12/13 on v_12_0, v_12_1) | 1–2 | 0 | 1–2 (test cache + 2.5 GB node table) | memory note: ≈ 1 min/variant warm |
| §8.3 validation evidence | 0 | < 0.5 | 0 | stored member scores |
| §8.4 forward-in-time (2 cuts + 4-origin rolling, v1/v2/v3/v4a, plain+fb, arms B,C) | 0 | 3–4 | 0 after export | ≈ 50 fits on smaller train sets |
| §8.4 LOSO (Ransomwhere-excl., WYB, Real-CATS × v3/v4a/v5 × plain/fb) + exclusion-only rows | 0 | 1–1.5 | 0 after export | 18 fits |
| §8.5 era probe | 0 | 1 | 0.5 (aggregate 2 × 2.5 GB node tables) | HGB regressors |
| §8.6 calibration / base rate | 0 | < 0.1 | 0 | stored scores |
| §8.7 evasion (tree members) | 0 | 0.5 | 0 | modify cd_/cs_ columns, rescore model.pkl |
| §8.8 figure data + 4 example graphs + time-of-day sample | 0 | 0.5 | 0.5 | |
| §8.8 inference time | 0.1 | 1 | 0 | ~20 addresses via bitcoind/electrs (availability not verified) |
| Reports §9 | 0 | agent 1–2 days | 0 | |
| **W5 total** | **≈ 1–2** | **≈ 15–25 compute + ≈ 3–4 agent days** | **≈ 3–5** | |

Critical path: W1 graph_meta (years for valid/train, valid/test component ids, Louvain ids, white_kind, source
membership) → group-OOF + cluster bootstrap → selection of the fresh-address result (needs W2 scores) → final
re-validation of seed rows (needs W3 seeds) → reports. The gate and every class (a) number can be done now, in parallel
with W1, because they need only stored scores and the test-year/no-overlap arrays.

## 5. Dependencies

Needs: from **W1** `graph_meta` (incl. validation years, components within validation, test components and Louvain
ids, white_kind, source membership, target_exposed), the year × family × source table (cut points for §8.4), the
appendix definitions; from **W2** member scores of v_12_1, SAGE+AE as-of, v5a trees (npz in the existing
`names/labels/scores` format, valid + test) and the e_8_3…e_8_6 configs; from **W3** `_s43/_s44` v_12_0 scores and the
e_8_7/e_8_8 configs; from **W4** baseline scores in the same npz format; from the **queue** a disk slot for the
feature export, the node-table aggregation and (optionally) the Table 12 re-score.
Provides: the gate verdict (W-all); group-OOF selection of the fresh-address result (W2, decision 0.1); OOF + bootstrap
machinery for decisions 0.3/0.4 (W2, W3); exported feature matrices (W4.2 LR/RF baselines become disk-light); the
number diff and reports (§9).

## 6. Answers already established (for W1)

- **Gate values (stored → recomputed):** e_8_1 AP 0.86171 → 0.86171, AUC 0.95548 → 0.95548, flagged 4,191 = 3,859 TP +
  332 FP → same, τ 0.651134, τ_r 0.115484, valid OOF AP 0.86511 → same; e_6_1 AP 0.83564 / AUC 0.94629 / TM 0.81282 /
  τ 0.670886; e_7_0 AP 0.84761 / AUC 0.95038 / TM 0.82758 / τ 0.651724; GINE v_12_0 AP 0.84724 (raw), 0.84712 (clipped,
  result.json); also e_8_0 0.86090, e_8_2 0.85887, e_4_5 0.82484 (280 FP = Table 16 total). All "match"; no stop.
- **e_8_1 stacker** (CHECK ^x2b closed): sage_autoencoder_nc 0.1764, gine_nc 0.2952, tabular_f3 −0.1068, tabular_f3_fb
  −0.0382, tabular (v1) 0.0374, tabular_f4 0.0214, tabular_f4_fb 0.0458, **tabular_f5 (plain, v_11_0) 0.3726**,
  tabular_f5_fb 0.0991, intercept −1.1874 (LR C=1, logits). e_6_1: v4a plain 0.4681, v4a fb 0.3849, gine_f3 0.2861.
- **Table 4 (replace the mock):** train 263,219 / 42,031 anomalies (16.0%); validation 44,482 / 6,684 (15.0%); test
  43,800 / 6,362 (14.5%); total 351,501 / 55,077 (15.7%). Source: split_report.json families; confirmed by the v_11_0
  training log ("train 263219 (42031 anomalies)") and validation npz (6,684). Paper ^d1, ^q2 ("14.5% of our graphs"),
  Table 4 total and ^d6 "51,077 anomaly graphs" must change. split_v4 also excluded 4,801 graphs (train graphs left
  without transactions after pruning; split.py:283-291) — answers the ^d14 CHECK about excluded graphs.
- **Every test family is in train** for split_v4 (family_of over split_report labels: 0 test families missing).
- **Pruned training graphs 73,271** ✓ (split_report `pruned.graphs`); 703,946 transactions pruned.
- **7,963 no-overlap graphs** ✓ (1,023 anomalies); e_8_1 no-overlap AP 0.8666.
- **Cerber + Locky = 1,975 / 6,362 = 31.0%** of test anomalies ✓; 2016+2017 = 2,109 = 33% ✓.
- **BitMEX 336,000:** hard_whites_v3.json `capped["exchange:bitmex"] = {available: 335,932, kept: 3,000}` — the
  figure is the tag-pack size; cite the pack, not a proof-of-reserves post.
- **Miner whites 7,679** all `source: graphsense` (caps: braiins 4,870→3,000, deepbitnet 31,105→3,000, …) — i.e. pool
  addresses from tag packs, distinct from the block-sampling rule.
- **Figure 10 / ^x7 wording:** "+0.07 investment scams and reported ransomware, +0.06 darknet" reproduce only as gains
  over the best of *tree v5 and GINE* (report/paper_notes_data.py:76 plots Tabular v5, GINE, ensemble), not over "both
  networks" (vs SAGE+AE the gains are +0.025, +0.042, +0.006). "At least as good as both networks in all twelve" holds
  (0 of 12 worse). Caption and text must name the plotted models.
- **^x3 CryptoWall 0.524/0.294/0.028, giveaway 0.329/0.267/0.403** = S1 members (ensemble_v4.json: SAGE+AE f2, GINE f2,
  tabular f2) on D4 — class (a); "earlier members" should say "members of step S1".
- **^x5** S2 network-reseeded thresholds 0.631–0.675, precision 0.912–0.924 ✓ (e_4_0/1/2). **^m13b** v_8_0 vs v_8_1:
  AP 0.8119/0.8108, macro 0.1617/0.1696, FAR 0.84%/0.64% ✓. **^l3** 73.4% ✓. **^x6b** 0.409 ✓.

Number classes (§8.1), sample of 45 numbers across §1, §5, §6, §8, §9, §10:

| Class | Sample count | Examples (status) |
| --- | --- | --- |
| (a) stored predictions | 24 | 0.862, 0.955, 0.921/0.607/0.89%, 3,859/332, 4,191, 0.738, macro 0.21, era-neutral 0.845, 3,809/3,648 at 300 FA, 0.014 [0.012–0.016], 1.6–3 pp, review 6,290/1,812/89.1%/12.0%/4,478, 28.8%, CryptoWall 0.358→0.152, year recalls, 73%, Table 10, Table 11 S1–S4, Table 13 tree/ensemble rows, ^x11 GNN numbers (+0.049/+0.043/+0.028/+0.023), ^x3, ^x5, ^m13b, Table 16 (all same; ^x7 wording issue) |
| (b) tabular ablation rerun | 7 | ^x10 coarse 0.835, no-overlap 0.846→0.860, year control +0.015/+0.008/r 0.38, blackmail 0.243→0.303 (data/models/v7/validate_degree_model*.json, time_control_chain_degree.json, ablation_counterparty.json); ^x15 0.8297±0.0009, 0.846→0.851 (validate_degree_model_asof.json); ^q4 0.812→0.847; Table 14 co-spend/hub/exposure/reweighting; ^l5 1,113 (data/models/v6/ablation_tabular.json) |
| (c) GPU re-score | 3 groups | Table 12 (36 cells, perturb_node_chain.json), Table 13 0.778/0.799, ^x15 0.728 (`asof` variant) — all verifiable from JSON |
| (d) other dataset / pilot | 6 | Table 15, D2 layer spread, GAT 0.822→0.924 / 528→187, D1 hold-out 2%/0.71/87%/32%, pilot 0.701/0.686/0.707, D3 exposure 19%/0.938/0.937 |
| (e) data counts | 9 | 351,501 ✓; 300,424/51,077 ✗ (→ 296,424/55,077); Table 4; 73,271 ✓; 7,963/18%/82%; 99,824 ✓; 7,679 ✓; 31% ✓; 34–255 ✓ |
| (f) literature | — | Chainalysis, Table 1, Elliptic figures (out of scope) |

Extrapolated over ≈ 450 result numbers in §5–§10 (≈ 950 numeric tokens incl. section/table refs and equations):
(a) ≈ 55%, (b) ≈ 12%, (c) ≈ 10% (mostly Table 12), (d) ≈ 10%, (e) ≈ 13%. GPU re-scoring is needed only for class (c)
*intervals*, never for the number diff itself.

Paper numbers whose source run I could not find: Table 14 "era-balanced training +0.003 ROC AUC" (no run, script,
log or JSON mentions era/year balancing anywhere outside paper_run/); ^x14 "71% of nodes keep the same values, mean
log count −0.21" (not in data/models/v8/build_node_chain_asof.log; memory note only); ^s4 "random whites 2020–2022
1.0–1.1%" and "exchange customers 25% of training graphs" (not stored; recomputable from stored scores + years /
white_kind); ^d4 "2.4–2.7% of whites from 2020 scored ≥ 0.8" (probably data/models/hard_mining/oof_train.log, not
confirmed); "1.5 hops" variants (pilot, not traced).

§8.5–8.8 feasibility: era probe feasible (years + feature tables; node-statistic aggregation needs one pass over
node_chain_v1.npy and node_chain_asof_v1.npy, 2.5 GB each, disk slot); calibration/base rate trivial from stored
scores (stacker is an LR fitted on validation at 15.0% prevalence; test 14.5%); evasion feasible for tree members only
(cd_/cs_ columns, model.pkl ≈ 7 MB each); figure data for Figures 6–10 already computable (report/paper_notes_data.py);
real-data figures need a sample pass (§2.12); inference time needs a scope decision (§2.12).

## 7. Questions only the author can answer

1. Gate protocol: accept that the gate (and stop rule 0.6) uses the legacy stratified-OOF thresholds, and that
   group-OOF τ/τ_r give new, separately labelled operating-point numbers?
2. Figure 7: plot the coded 10 rates (0.05%–50%) or 0.1%–5% only? Rule 1.9 needs the exact list.
3. Paper totals 300,424 white / 51,077 anomalies (14.5%) vs split_v4 296,424 / 55,077 (15.7%): which source did the
   paper use? (Affects ^d1, ^q2, ^d6, Table 4, abstract.)
4. Where does the Table 14 "era-balanced training +0.003 ROC AUC" row come from (dataset, run)?
5. Conti: replace leave-one-source-out by exclusion-only (15 test graphs)? For Real-CATS exclusion, drop its benign
   exchange-customer whites too?
6. Forward-in-time: preferred cut years (default proposal from the test anomaly years: 2020 and 2021, giving
   2,465 / 1,440 late test anomalies), and is arm B's validation "latest pre-gap year of split_v4 validation"?
7. Inference time: include per-address graph retrieval (electrs) or only feature extraction + scoring?
