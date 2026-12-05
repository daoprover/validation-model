# Cross-review round 2: W4 auditor on W2_findings.md

Read-only. Evidence comes from the real code at HEAD 80439c2 and from my own W4 audit (`reports/xval/W4_findings.md`).

## 1. Checks of W2's claims

**W2 claims confirmed:**
- **e_6_1 already uses both v4a twins.** `models/ensemble/ensemble_v7_f4a.json` contains `tabular_f4a` (`hyperparams_v7_f4a.json`) and `tabular_f4a_fb` (`hyperparams_v7_f4a_fb.json`). Dropping e_6_1b is correct.
- **e_8_3 is defined correctly.** `ensemble_v8_nc_asof.json` = the e_6_1 members plus `gine_nc_asof`.
- **Exact v4a/v5a need post-tag code.** `models/tabular/features.py:337,345` binds one table file per feature set, so new feature-set keys and a post-tag commit are required. This agrees with my reading.
- **v5 is pooled by role from `v7_counterparties`, not from the node table.** This agrees with W4 §2.6: same chain passes, different counterparty set (full GEXF, three roles) and different statistics.
- **`perturb_node_chain.py` hard-codes tip means and needs `scores_test.npz`** (lines 47 and 131). Confirmed.

**Corrections and disagreements:**
1. **W2 §6 calls 182,789 "tensor elements, buffers included (not a parameter count)".** It is the parameter count. I instantiated GINE v_12_0 on CPU (`typed_chain`, edge dim 8, v3 = 82 graph features, pooling mean/max/target): `sum(p.numel() for p in model.parameters())` = 182,789. GINE has no buffers (LayerNorm and trainable ε are parameters). W1 item 2 can use this number as the parameter count.
2. **W2's queue says "2024 GINE (a) while the pass script is written". That cannot happen.** (a) is the variant with the most new code: an address-only projection, thesis node/edge features and a new `node_features` mode with hyperparams plumbing. No such mode exists (`dataset/graph_cache.py:53`). That is 0.5–1 dev day plus a dry run to measure projected edge counts, because pairs can reach 2,500 per transaction and the sampler budgets nodes only (`graph_cache.py:637`).
   - (b) needs either nothing (JSON on the residual body) or about 45 lines (`graph_gine_2024` copied from `e0f4a38`).
   - **Resolution:** queue (b) in that slot. Its 5.5–11.5 h covers writing and testing the pass script. (a) follows later, once its code is tagged.
3. **W2's GPU total is right as a W2 subtotal, but the plan-wide totals move up.**
   - Tier 1 = resume 3.5–4.5 + scoring/re-scoring ≈ 0.5 + W4.1 9–19 = **13–24 GPU h** (plan ≈ 20).
   - Tier 2 = GINE as-of retrain 7–9 + SAGE+AE as-of 8–9 + as-of seeds 14–36 + tip seeds ≈ 33 (2 × (9.1 + 7.6) h, history files) + placement 12–20 = **74–107 GPU h** (plan ≈ 80).
   - The packing win (§2.5) does not exist in code: there is no multi-model mode in `models/`, `cli.py` or `scripts/`.

## 2. Conflicts between W2 and W4, with resolutions

**2.1 Merging the BitcoinHeist daily-window pass (W4.3 Tier 2) with W2.3's exact as-of pass**

**Technically possible in one script, but not as a default.** Both passes walk blocks via `index.block_scan._fetch_block`, which returns the block, `spenttxouts` and the block time (`index/block_scan.py:63-69`). Four differences make a merged script risky:
- **Parsing gap.** BitcoinHeist needs links from one transaction to another within the day: starter transactions are those whose inputs come from outside the window, and length/weight/count follow paths from them. `utils/bitcoin_codec.parse_block` skips the outpoints (`offset += 36`, lines 207-209), and `spenttxouts` holds only (value, script) (lines 235-247). The merged pass would need a codec change (store prev txid:vout) and a `txid()` for every transaction.
- **Parallelism.** W2's pass applies counters in strict block order in the main process. BitcoinHeist is independent per day, so workers would handle day-aligned block ranges. Block times are not monotonic, so day assignment needs a rule.
- **RAM.** W2 estimates 12–17 GB. A BitcoinHeist day DAG adds several GB (up to ~700k transactions per day in recent years) on top of 10 workers. `free -g` shows 30 GB total and 11 GB used now, so the merged pass risks OOM.
- **Schedule.** W2.3 is on the critical path (decision 0.4, then retrain, then selection, then seeds) and needs about half a day of script work. BitcoinHeist is Tier 2 and needs 2–3 days plus validation against the CSV. Merging would delay W2.3 by 2+ days to save one pass of about 2–3 h (full pass `chain_degree`: 1 h 58 min).

**Resolution:**
- Factor out a shared block iterator: ordered fetch, checkpoint and resume, reused from `chain_degree.py`.
- Run W2.3 as soon as it is ready.
- Run BitcoinHeist as its own disk-slot job later. Its range is only the dataset's years (≈ blocks 215k–975k), not 0–975k.
- Merge only if the BitcoinHeist script has passed its CSV validation before W2.3's slot starts.
- Update plan §7.3 and §10 to say this.

**2.2 Which node tables the W4 runs use**

- **Placement control (W4.5): tip tables.** The pre-registered comparison (decision 0.5, `runs/DECISIONS.md:26-27`) is against GINE `v_12_0`, which uses the tip table `node_chain_v1.npy`.
  - (i) shuffles `node_chain_v1`.
  - (ii) uses typed nodes + graph-level `v5` (tip).
  - An as-of placement control would need W2.3's exact `node_chain_asof_v2` and an exact v5a. W2 itself notes that an approximate v5a ≈ v5, so it is meaningless. Keep the as-of placement control Tier 3, and state that the placement experiment explains the mechanism with tip statistics.
- **2024 GINE (a): no chain table at all.** Its inputs are fee, amount and time label only. It is a valid baseline against both named results, so pair it with both.
- **2024 GINE (b): tip `node_chain_v1`.** It isolates architecture, so its pair is single-network `v_12_0` (same table and edges). An as-of twin (b′) on the exact table, paired with v_12_1/v_12_2, is optional Tier 3 at 5.5–11.5 GPU h.
- **W2 missed this for W4.2 (LR/RF).** Set v5 is tip-leaky. For the fresh-address comparison, add LR/RF on v4a (or exact v4x after W2.3). Set v1 has no chain features and serves both results. Cost: CPU minutes.
- **W2 missed this for W4.3.** BitcoinHeist daily-window features, and the Tier-1b daily income/neighbours from graph records, are computed inside past windows. They are as-of by construction, so they make a natural non-leaky baseline for the fresh-address result. Say so in §7.3.

**2.3 Dev commits after the frozen tag**

W2 proposes a second tag for the exact v4a/v5a code. W4 needs post-tag code too:
- the projection and thesis mode;
- `graph_gine_2024`;
- the shuffle wrapper;
- LR/RF in `train_tabular.py`;
- a parameterised Table 16 script;
- the BitcoinHeist script.

W2's `perturb_node_chain.py` patch (mean variants, `--split`) overlaps with my W4.5(i). Both need node-table transforms.

**Resolution:**
- **One place for node-table transforms.** Put shuffle and mean-replace in `dataset/node_chain.py`. Training (W4.5 i) and `perturb_node_chain.py` (W2.2) both import them. Seed by graph stem, not by dataset index (`perturb_node_chain.py:79` uses `2000 + idx`).
- **Incremental run tags.** Tag `paper-run-2026-12-r2`, `-r3` … in a **second worktree** (e.g. `../vm-run`). Never move `vm-frozen` while the queue runs from it: the queued resume uses `/home/sempai/Projects/vm-frozen/cli.py` (`runs/gpu_queue.txt`).
- **Gate for each tag:**
  - the 115 existing tests plus new tests pass;
  - a regression check shows existing modes are unchanged. For example, score about 500 validation graphs with `v_12_0` from both worktrees and require identical scores; and require `node_feature_dim` / `model_edge_dim` to be unchanged for `base`, `typed` and `typed_chain`.
- RUNLOG records the tag per run.
- Existing-mode runs stay on `vm-frozen`: resume, seeds, SAGE+AE as-of (whose config only sets `node_chain_table`), and W4.6 layers.

**2.4 GPU queue order (merged W2 + W4 proposal)**

1. chk_v_12_1 → GINE as-of resume (3.5–4.5 h)
2. Score v_12_1 on validation and test, then W2.2 reliance check (minutes)
3. **2024 GINE (b)** (5.5–11.5 h; meanwhile, write the W2.3 pass and the W4.1(a) code)
4. **[disk slot: W2.3 exact pass, ≈3 h, nothing else on the HDD]**
5. Exact re-scores, then decision 0.4
6. GINE as-of retrain (if the change is material)
7. SAGE+AE as-of
8. Build the ladder and select (CPU)
9. **2024 GINE (a)** (3.5–7.5 h; its code is tagged by then)
10. Tip seeds (W3.1)
11. Placement (i), then (ii)
12. As-of seeds
13. **[disk slot: BitcoinHeist pass, 5–15 h]**
14. Tier 3

Placement (ii) can move ahead of the seeds: it is JSON-only and costs 4.5–6 h. (a) can move earlier if its dry run is done, because it does not depend on W2.

**Throughout:** CPU work runs with `MemoryMax`, never during a disk slot. This covers W4.2, W4.3 Tier 1a and W4.4 for e_8_1, which can run immediately.

## 3. What W2 missed (W4-relevant)

- **Table 16 for the fresh-address result (W4.4)** depends on W2's selection. Graph_meta white_kind replaces the directory listing in `data/models/audit/hard_white_breakdown.py` (last loop), which W2.2's harness also needs. e_8_1's Table 16 is already computable: random whites 320/28,559, exchange customers 12/7,737, all others 0, total 332.
- **Shared re-scoring path.** W2's re-scoring-collision point (`ensemble.member_scores` caches `scores_{split}.npz` next to `testing.model_path`) also hits W4.5(i): a shuffled model must never be scored by a config without the transform. Use separate `meta.version` and run directories for every control. The scores-path override that W2 requests from W5 covers both.
- **bitcoind I/O.** bitcoind's datadir is `/mnt/mydrive/bitcoin/data` on `sda` (rotational, the same disk as `cache_v4`; `ps`, `lsblk`). W2's "pause bitcoind sync during the pass" applies equally to the BitcoinHeist pass. An unmounted 931 GB SSD (`sdb1`) exists. If it is free (author question), moving the cache there would remove the HDD contention for every GNN run.
