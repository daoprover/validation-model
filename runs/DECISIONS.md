# Decisions fixed before any new test score is seen

Source: `paper_run/Run plan.md` §0 (Run plan v1), copied unchanged. Committed on 2026-12-05 before W2–W4
produced any test number. **Fixed from this commit on.** The author may change them only before the run
starts (author gate §11, "before W2–W4 test scores"); any later change is a deviation and is reported
as such in `reports/Work report.md`.

Paper text these decisions refer to: `reports/paper_snapshot.md`
(SHA-256 `e24f885de06f6da81dc28662bd86f7b81a199a578edf4469aad70b34fc423b48`).

1. **Two named results, always both reported.**
   - *Retrospective result* (judging past addresses with today's chain): the e_8_1 family (tip statistics).
   - *Fresh-address result* (R6): the best **as-of ensemble** among e_8_3, e_8_4, e_8_5, e_8_6 (plan §W2),
     chosen **only** on group-aware 5-fold out-of-fold validation AP.
   - The abstract leads with the fresh-address result; the retrospective result is reported beside it.
2. **Headline numbers are seed means.** The headline AP / ROC AUC of each named result is the mean ± SD
   over seeds 42/43/44 (n = 3). The seed-averaged ensemble (mean member logits over seeds) is reported as
   a secondary row and may not replace the headline afterwards.
3. **Selection fallback.** If two candidates are not separated on out-of-fold validation (paired bootstrap
   95% interval of the difference contains 0), they are called equivalent and the one with fewer members
   is kept.
4. **"Material" difference.** A change is material if the validation AP difference exceeds 0.003
   (≈ the single-network seed SD). Retraining after the exact as-of pass (W2) happens only if the change
   is material on validation.
5. **Pre-registered primary comparisons** (all others are descriptive): fresh-address vs retrospective
   result; each as-of ensemble vs its tip mirror (pairing table in plan §W2); 2024 GINE vs final ensemble;
   placement control vs per-node statistics.
6. **Stop rule.** If the re-validation harness changes any already-published headline number by more
   than rounding (e.g. AP 0.862 → not 0.862 ± 0.0005), stop new training and report first.

## Standing rules (plan §1, prompt hard rules)

- split_v4, the labels and the graph cache are never changed (checksums: `runs/CHECKSUMS.txt`);
  hold-outs are restrictions of split_v4.
- The test split is scored, never used to choose anything. Stacker-level choices use group-aware
  out-of-fold validation (folds by transaction-connected component).
- Every model stores per-graph validation and test logits/scores joined to `runs/graph_meta.parquet`.
- Tiers and cut order of plan §10; never cut Tier 1, never cut half of a seed pair.
- Licences, the Conti provenance and the data-release decision belong to the author (gates §11).

## Clarifications agreed before any new test score (2026-12-05)

Agreed by the author at the §11 gate ("Accept all defaults", 2026-12-05, after the cross-validation;
no W2–W4 test score existed). They clarify, not replace, decisions 1–6 above. Source: `paper_run/Run plan (executed).md` C16, C28–C35.

- **To 3 (equivalence):** two candidates are equivalent if the cluster-bootstrap 95% interval of their
  out-of-fold validation AP difference contains 0 **or** |Δ| ≤ 0.003. Then the one with fewer members is kept.
- **To 4 (material):** measured on the single network's validation AP (v_12_1 on the approximate vs the exact
  as-of table, same weights). It is a screening rule, not a significance claim (single-network seed SD ≈ 0.005).
- **To 5 (2024 GINE):** compared with both named results; the pre-registered primary comparison is against the
  fresh-address result.
- **To 5 (placement control):** (i) GINE retrained on node statistics shuffled within each graph, and (ii) GINE with typed nodes
  plus graph-level set v5. Pooled summaries of the same statistics (ii′) are descriptive only. Tip tables, paired with v_12_0.
- **To 2 (seed means):** the seed ensembles of the fresh-address result reseed every member (as-of networks
  and v4a/v5a trees, seeds 43/44). If the exact as-of pass succeeds, every headline as-of network, seed 42 included,
  uses the exact table. Validation comparisons are paired by seed; seed-42 validation numbers are labelled as such.
- **Cluster unit (rule 1.10, 1.4):** Louvain groups recomputed per split (seed 42, max_group 100) are the primary unit
  for group-aware out-of-fold folds and the cluster bootstrap in both splits. Transaction-component intervals are reported beside them,
  labelled "dominated by one cluster" (largest component: 16.1% of test, 20.8% of validation).
- **Gate protocol (6):** the acceptance gate and the stop rule use the published protocol (stratified 5-fold,
  random_state 42, 1e-6 clip). Group-aware τ / τ_r are new, separately labelled numbers.
- **Cut order:** as-of seeds rank equal to tip seeds; never cut half of a seed pair.
