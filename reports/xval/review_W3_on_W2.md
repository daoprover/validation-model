# Review of W2_findings.md by the W3 auditor (round 2)

Read-only. Checked against the code at HEAD 80439c2 and my W3 evidence (`reports/xval/W3_findings.md`).

**Verified and agreed (no action needed):**
- Member lists: `ensemble_v7_f4.json` (e_6_0), `ensemble_v7_f4a.json` (e_6_1), `ensemble_v8_nc_asof.json` (e_8_3) and
  `ensemble_v8_nc_gine.json` (e_8_2) contain exactly the members W2 lists. So e_6_1b is redundant, and the
  three tip mirrors e_8_2/e_8_0/e_8_1 do carry the extra v5 pair.
- `StratifiedKFold` is at evaluation/ensemble.py:173 and the only `np.savez` of ensemble output is at line 217
  (test only). My W3 file had wrong line numbers here (155–156); I have corrected them.
- v_12_1 history: 23 epochs, best at epoch 21 (0.8283), warm epochs about 8.2 min. This matches the W2 resume
  estimate.
- `hyperparams_v7_f4a{,_fb}_s43/_s44.json` do not exist (`ls models/tabular | grep f4a` shows only the two
  base files).

## 1. Disagreements with W2's claims or estimates

**1.1 "Exact last height from cache timestamps" is not free (W2 §2.3, §5).**
- The cache index meta has no time field. Its keys are label, num_nodes, num_edges, full_nodes, full_edges,
  sampled_transactions, has_target and transactions (graph_cache.py:222-233). Timestamps exist only inside each
  `.pt` record (`record["timestamp"]`, features.py:75).
- The tabular pickles keep only `year_last` at day precision (features.py:63-64, 94).
- So the exact h_g needs a read of all 351,501 cached records. That is a disk-heavy job, roughly as long as one
  cold GNN epoch (epoch 0 of v_12_0 took 30.6 min to read the train records, from history.jsonl), so about
  0.5–1 h of disk slot. W2 did not cost it.
- **Resolution:** add "W1 graph_meta first/last block: one cache read, ≈ 0.5–1 h disk slot" to the budget. Run it
  in the same disk slot as the cache checksum (STATE.md lists the full cache content hash as not done) and before
  the exact pass.
- Alternative: compute h_g inside the exact pass by matching `transaction_key(txid)` against the sorted
  graph transaction keys from `index.pkl`. Emission then has to be deferred to the end of the graph's known
  day (`year_last`), with a per-day increment log so values can be rolled back to h_g. This is more code but
  needs no extra slot.

**1.2 Fold unit for the group-aware OOF stacker (W2 §2.5, §5: "StratifiedGroupKFold by component_id").**
- Transaction-connected components are probably dominated by one large cluster (W3 §2.1). Evidence:
  - one 31,834-graph component before the Louvain cut (Paper.md:280);
  - pruning touched 73,271 train graphs = 28% of train (split_report.json);
  - the split assignment ignores links between groups.
- With one giant group, StratifiedGroupKFold cannot balance either the folds or the class shares.
- **Resolution (one shared rule for W2, W3 and W5):** use GroupKFold(5) by validation component if the largest
  component holds < 20% of validation graphs; otherwise use the split's assignment group (refined Louvain
  group, ≤ 100 graphs). Report the transactions shared across folds. W1 computes both ids
  (`index.pkl` + union-find; Louvain re-run with an exact-reproduction check).

**1.3 GPU total.**
- W2's 33–60 h for W2 alone, plus W3.1 (tip seeds, about 34 h: GINE 9.1 h + SAGE+AE 7.6 h per seed, from the
  v_12_0 histories), plus placement 18 h, puts Tier 2 at **≈ 85–110 GPU h**. The plan says ≈ 80.
- The §10 claim that packing (§2.5) cuts this "2–4×" does not hold. The realistic gain is about 30% per
  GINE + SAGE+AE pair, and packing needs a rewrite of `train_gat.py` outside the frozen tag (W3 §2.5).
- **Resolution:** state Tier 2 as ≈ 90–110 h (≈ 5–6 GPU days without restarts). Make the cut order in 2.1 below
  explicit.

## 2. Conflicts between W2's proposals and W3

**2.1 Decision 0.2 vs the cut order: as-of seeds are cut before tip seeds.**
- The plan's §10 cut order is "… → e_8_4 → as-of seeds → placement (ii) → tip seeds".
- But decision 0.1 makes the fresh-address result lead the abstract, and decision 0.2 requires its headline to
  be a 3-seed mean. Cutting as-of seeds first leaves the lead result without its headline statistic, while the
  secondary result keeps one.
- **Resolution (§10 replacement):** "as-of seeds of the selected networks rank equal to tip seeds; if one must go,
  cut the tip seeds (e_8_1 then reports seed 42 plus the 3-seed S2–S4 history)."
- Queue: keep W2's dependency chain (selection before as-of seeds). Let the tip seeds fill the GPU while the
  exact-pass script is written, if 2024 GINE (a)/(b) are not ready.

**2.2 Which table the as-of seeds train on (W2 §2.5, decision 0.4).**
- If |Δ| ≤ 0.003, W2 keeps v_12_1 (trained on the approximate table) and scores it on the exact table.
- It leaves open whether the s43/s44 GINE runs then train on the approximate or the exact table. A seed mean
  is only valid if all three seeds follow the same recipe.
- **Resolution:** if W2.3 succeeds, train every as-of network that enters a headline (seed 42 included, as v_12_2)
  on the exact table, whatever Δ is. Decision 0.4 then only decides whether v_12_1 results are reported as
  "unchanged". Cost: +7–9 GPU h, which W2 already calls likely. This changes decision 0.4 and must be settled
  before the run starts (author gate).

**2.3 Tree seeds for the fresh-address seed ensembles (W2 §2.5 0.2, question 4).**
- e_7_4/e_7_5 reseeded every member. W3.1 rebuilds e_8_1 with aligned `_s43`/`_s44` trees (all 21 exist).
- The pre-registered comparison "fresh vs retrospective" must use the same seed recipe on both sides.
- **Resolution:** reseed all tree members (CPU minutes). For any as-of candidate this needs new configs and
  runs for v4a/v4a_fb (or exact v4x/v5a) at s43/s44.
  - Everything else already exists: tree v1/v3/v3_fb s43/s44, and the f3 GNN seeds `v5/gine/v_8_0_s43/_s44`
    and `v5/sage_autoencoder/v_8_0_s43/_s44` with stored validation and test scores.
  - So e_8_3/e_8_4 per seed need only the as-of GNN seeds.
  - Tree seeds barely move AP (SD 0.0003–0.0009, W3 §6.6), but they keep the recipe identical.

**2.4 The 0.003 materiality rule and the 0.3 tie rule (W2 §2.5).**
- 0.4 as W2 words it (same checkpoint, two tables): this is a deterministic difference with no seed noise. 0.003
  is a practical threshold and that is fine. Note that the decision text's justification "≈ single-network seed
  SD" is loose: the measured single-network validation SD is 0.0009–0.0077 (W3 §6.6).
- 0.3 as W2 words it: "paired-bootstrap CI contains 0". The bootstrap covers only the sampling of graphs, not
  training seeds.
  - Validation OOF AP of ensembles varies by **0.0019–0.0026 SD across seeds** (e_3/e_4/e_6/e_7, from
    result.json `stacked.valid_cv`).
  - Seed 42 is +0.0027 to +0.0043 above the mean of seeds 43/44 on validation in every family.
  - All candidates are seed 42, so the comparison is paired. But a gap < 0.003 between two candidates is within
    one seed's validation noise.
- **Resolution (0.3 text):** "Candidates are equivalent if the cluster-bootstrap 95% interval of the OOF AP
  difference (validation, same draws for all candidates, unit as in 1.2) contains 0 **or** the difference is
  ≤ 0.003. Among equivalent candidates keep the fewest members; on equal count, the higher OOF AP."
  - An iid bootstrap on validation would be too narrow and would favour the larger ensembles. Use the
    cluster unit.

**2.5 Ensemble ids.** W2 suggests e_8_9, e_8_10, e_8_11 for the new mirrors and leaves the as-of seed
ensembles unnamed.
- `e_8_10` and `e_8_11` match the prefix `e_8_1*`, which collides with e_8_1 in globs and prefix filters.
- **Resolution:** name the mirrors in a new series (e_9_0 = e_6_0 + GINE nc, e_9_1 = + SAGE nc,
  e_9_2 = e_6_0 with the f3 GNNs replaced by nc).
- Name every seed ensemble `<base>_s43` / `<base>_s44` (e_8_1_s43 = e_8_7 alias, e_8_5_s43, …), with aliases in
  `runs/RUN_INDEX.csv`. This also covers the mirrors' seed versions. Those cost CPU only once W3.1 exists:
  tip GINE/SAGE nc seeds plus the existing v4/v4_fb s43/s44 trees.

**2.6 Primary mirror comparisons at seed level.**
- Pair by seed: as-of ensemble s_k vs mirror s_k, for k = 42, 43, 44. Report the three differences and their
  mean, plus the cluster-bootstrap interval for seed 42.
- Only the selected as-of ensemble gets seeds. The other ladder rows stay single-seed and are labelled so.

## 3. Things W2 missed

1. **RAM collision between CPU jobs.** The exact pass needs 12–17 GB (W2) and the W1 Louvain re-run needs
   8–16 GB (W3 §3.7) on a 30 GB machine. Neither may overlap the other, nor a GNN run. Run both under
   `systemd-run -p MemoryMax=…` and in the queue as disk/RAM-heavy slots.
2. **Scoring happens implicitly on the GPU.** `member_scores` scores any GNN without `scores_{split}.npz` on the
   GPU inside `cli ensemble` (ensemble.py:48-82; v_12_0's scores were written during the e_8_2 step). Every
   as-of seed network needs an explicit scoring job before the ladder or seed ensembles run on CPU.
   W2 notes this for v_12_1 only.
3. **Scores are probabilities, not logits.** They are stored as float64 from float32 `exp(log_softmax)`
   (ensemble.py:59-64, 81), and the stacker clips at 1e-6 (85-87). The re-scores on the exact table (W2.3) and the
   seed-mean rows should store logits (rule 1.5), or as-of vs tip differences near p ≈ 1 are quantised.
4. **No bootstrap code exists at all** (`grep -rIl bootstrap` finds only Markdown). W2's validation-OOF paired
   bootstrap, decision 0.3 and every mirror interval depend on W5 writing it. It is on the critical path of the
   W2 selection, so it belongs in the Tier 1 harness, not later.
5. **Seed-42 validation optimism and the fresh-vs-retrospective comparison.**
   - e_8_1's seed-42 OOF AP (0.8651) may be inflated, like the other seed-42 rows, by about 0.003.
   - An as-of network trained fresh on the exact table has not been through the same seed-42
     development-selection loop.
   - So the primary comparison on validation should use 3-seed means on both sides, not seed 42 alone.

## 4. Proposed net changes to the plan (W2 × W3)

| Item | Change |
| --- | --- |
| §10 budget | Tier 2 ≈ 90–110 GPU h; drop the "2–4× by packing" claim |
| §10 cut order | as-of seeds of the selected networks equal to tip seeds (2.1) |
| Decision 0.3 | cluster bootstrap on validation, same draws; equivalent if CI ∋ 0 or Δ ≤ 0.003 (2.4) |
| Decision 0.4 | if W2.3 succeeds, all headline as-of networks are trained on the exact table; Δ is reported (2.2) |
| Rule 1.4 folds | component if the largest < 20% of validation, else assignment group (1.2) |
| Rule 1.7 ids | mirrors e_9_x; seed ensembles `<base>_s4x` (2.5) |
| W1 | exact first/last block from one cache read (0.5–1 h disk slot) (1.1) |
| W2.8 | reseed tree members too; new v4a/v4x/v5a s43/s44 configs (2.3) |
