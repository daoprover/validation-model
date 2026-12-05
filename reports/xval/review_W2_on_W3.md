# Cross-review: W2 (fresh-address track) on W3_findings.md (seeds and statistics)

Reviewer: W2 auditor, round 2. Read-only. Evidence comes from the repository and from my W2 audit
(`reports/xval/W2_findings.md`). Each point gives: claim → finding → proposed resolution.

## 1. Disagreements with W3's claims or estimates

1. **Line references into `evaluation/ensemble.py` are off; the substance is right.**
   - StratifiedKFold is at `ensemble.py:172-174`, not 155-156. `run_ensemble` spans 152-230, not 142-170.
     `_logit` clipping is at 85-87. `split_years` is at 137-149.
   - Correct statements: the folds have no groups; GNN members are scored on the GPU inside `ensemble` when
     their `scores_*.npz` is missing (53-65); scores are stored as probabilities.
   - Resolution: correct the line numbers before W1 copies them into `w1_facts.json`.
2. **"All 21 aligned `_s43`/`_s44` tree members exist": true for e_8_1 only.** The as-of trees have no seed
   twins: `ls models/tabular` shows no `hyperparams_v7_f4a{,_fb}_s43/_s44.json`, and no v5a or exact-v4a configs
   exist at all.
   - Decision 0.2 makes the fresh-address headline a mean over 3 seeds, so it needs every member per seed, as
     e_7_4/e_7_5 had (`ensemble_v7_f5_full_s43.json`).
   - Resolution: W3 §3.2 should add "as-of trees: v4a (or exact v4x) plain + fb, and v5a if built, × s43/s44 —
     CPU minutes (8 trials × 17–30 s, `v_10_*/result.json`)".
3. **As-of seed cost.** W3 §5 says "≈ 17 GPU h per seed pair of networks (9.1 + 7.6 h)". That is one seed with
   both networks. Seeds 43 and 44 together cost 30–36 GPU h, which matches my estimate. If only GINE is
   selected (e_8_3), they cost 14–18 h.
   - The plan's "as-of seeds 18" covers only the GINE-only case.
   - Resolution: budget W2.8 as 14–36 GPU h conditional, in §10.
4. **Cluster unit.** W3 proposes the assignment group as primary and the component as sensitivity. Assignment
   groups are linked by shared test–test transactions (W3's own 2.1(b)), so a group bootstrap is anti-conservative
   by construction.
   - Resolution (compatible with W3's degeneracy rule): keep the component as primary when it is not
     degenerate. When it is, report the component interval labelled "dominated by one cluster", together with the
     group interval. Do not present the group interval alone as the primary interval.
   - This is an author decision before the run (W3 Q1). I agree with the n_eff and largest-cluster reporting.

## 2. Conflicts with W2

5. **Folds for the out-of-fold stacker (rule 1.4, decisions 0.1/0.3).**
   - W2 needs group-aware out-of-fold scores on validation for selecting among e_8_3…e_8_6. W3 §2.2 proposes
     components if the largest holds < 20% of validation, otherwise assignment groups.
   - Two additions for the selection use:
     - (a) use `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, not plain GroupKFold. With 6,684
       validation anomalies (`e_6_1/result.json` TP+FN) and Cerber/Locky hubs, plain GroupKFold can leave a
       fold with very few anomalies.
     - (b) **one fixed fold assignment, saved in `graph_meta` (fold_id), shared by every candidate and every
       mirror**. Then OOF AP differences are paired.
   - Leakage across folds matters little for a 7–11-coefficient logistic stacker. The fold unit therefore
     changes the OOF AP level more than the ranking between candidates. Report the transactions shared across
     folds, as W3 proposes.
   - Resolution: accept W3's rule with (a) and (b). W5 implements it. W1 stores fold_id.
6. **The paired bootstrap on validation (decision 0.3) needs validation draws too.** W3 §3.6 designs shared
   draws for **test** only. Decision 0.3 needs a paired bootstrap of out-of-fold validation AP (best minus
   candidate).
   - Resolution: draw and save `reports/bootstrap_draws_valid_<unit>.npz` the same way (same unit as the folds).
     It applies to out-of-fold scores, so the stacker is not refit per resample. State that the interval
     conditions on the fitted out-of-fold stacker, as rule 1.10 already does for test.
7. **Seed-42 validation optimism (W3 §6.6) and W2 selection.**
   - All four as-of candidates and their mirrors are seed-42 runs, so the comparisons are paired by seed and
     the bias cancels. That is fine.
   - Decision 0.4 compares the **same checkpoint** on two node tables: no seed noise. W3 §2.4 agrees with my
     wording.
   - The risk is the fresh-vs-retrospective comparison: if the headline uses 3-seed means (0.2) while the
     selection used seed 42 only, the selected candidate's validation advantage is partly seed-42 optimism.
   - Resolution: write into 0.1 "selection on seed-42 out-of-fold validation; headline = 3-seed test mean of
     the selected ensemble; no re-selection after the seeds".
8. **As-of seed configs (W3 §3.1 last bullet).** `hyperparams_v8_nc_asof_s43/_s44.json` must copy the config of
   the **finally used** as-of network.
   - If decision 0.4 triggers the retrain on the exact table, the copies are of v_12_2 with
     `node_chain_table: node_chain_asof_v2.npy`, not v_12_1.
   - `dataset.seed` stays 42, which I agree with: it also fixes the node order that the exact table follows.
   - Resolution: create the seed configs only after decision 0.4.
9. **Seed-mean ensemble script (W3 §3.5).** It must also cover the fresh-address result: as-of networks plus
   as-of trees × 3 seeds.
   - It must not write into existing run dirs. W3's `…_seedmean/` dirs are fine.
   - Watch `ensemble.member_scores`: it caches by `testing.model_path` parent (`ensemble.py:53`), so every
     seed-mean member needs its own dir.
   - Resolution: one script for both named results.
10. **Queue order.** W3 says "the order in §10 is fine". W2 needs these steps before the tip seeds:
    exact pass (disk slot) → re-score → GINE as-of retrain (if material) → SAGE+AE as-of → selection.
    The as-of seeds then follow the tip seeds.
    - Tip seeds (W3.1, about 34 h) do not depend on W2, but they occupy the GPU for about 1.5 days. Putting
      them before the as-of chain delays the selection and therefore the as-of seeds (the critical path).
    - Resolution: in §10, after the resume, run 2024 GINE (b), then the exact pass, then the W2 as-of chain and
      selection, then the tip seeds, then the as-of seeds. Both seed pairs stay whole.
11. **Disk-slot contention.** W3's component and Louvain ids read `cache_v4/.../index.pkl` (378 MB) and stat the
    evaluation files. That is a disk slot (W3 §4).
    - W2.3 additionally needs the **exact last height per graph**. `index.pkl` meta has no timestamps
      (`graph_cache.py:222-233`: label, num_nodes, num_edges, full_*, sampled_transactions, has_target,
      transactions). The only stored source is the records' edge `timestamp` (`graph_cache.py:214`), so a read of
      every split_v4 record is needed.
    - Resolution: W1 builds graph_meta in **one** disk slot that reads index.pkl (components, groups) **and**
      every record's max timestamp (last height). It is scheduled before the W2.3 pass.

## 3. Missed by W3

12. **Group-aware out-of-fold scores change the published thresholds.** `valid_cv` and the F0.5 threshold of
    every published ensemble come from stratified, non-grouped folds. Rebuilding e_8_1 with grouped folds can move
    τ, and with it 3,859 / 332.
    - Resolution: the W5 acceptance gate reproduces the published numbers with the **old** folds. Group folds
      are applied to all re-built ensembles, both as-of and tip mirrors, never mixed within a paired comparison.
13. **e_8_7/e_8_8 and the fresh-vs-retrospective comparison.** The primary comparison (decision 0.5) pairs the
    selected as-of ensemble with e_8_1. Under 0.2 both are 3-seed means. The tip side therefore needs e_8_7/e_8_8,
    and the as-of side needs its own seed ensembles.
    - Rule 1.7 reserves ids for the tip side only.
    - Resolution: reserve e_8_12/e_8_13 (or similar) for the as-of seed ensembles, plus the three new tip
      mirrors (my W2 §2.4).
14. **Post-tag code.**
    - W3 needs only configs, a seed-mean script and the bootstrap module (W5); none touches the training code.
    - W2 needs `models/tabular/features.py` keys for exact v4a/v5a and the exact pass script.
    - W4 needs model and dataset code.
    - Resolution: the W3 seed runs (tip) run from the frozen tag. The as-of tree seeds need the W2 commit. Record
      the commit per run (rule 1.2).

## 4. Points of agreement (no action)

- Seed configs change only `meta.version`, `training.seed` and `testing.model_path`; `dataset.seed` stays 42.
  The same holds for the as-of seeds.
- Do not pack the tip seeds: comparability with the seed-42 runs, and frozen code.
- No bootstrap code exists. The 0.012–0.016 interval must be recomputed by W5.
- The 0.003 materiality threshold is a practical threshold for the same-checkpoint re-score, not a statistical
  test.
- v_12_1 timing: about 8.3 min per warm epoch, 26–28 min per cold epoch.
