# W4.3 BitcoinHeist baseline: Tier-1 definition and Tier-2 design (plan v1.1 C9)

Status: Tier 1 is ready to run once the meta pass has exported the matrices. Tier 2 is design only; no pass was started.

## Tier 1 (partial, CPU only)

**Features.** Two columns of set v1 (`models/tabular/features.py:25-26, 68-89`, cached in `tabular_v1.pkl`, exported as `v1_<split>.npz`):

| BitcoinHeist feature | Our column | Definition (per graph, over the target's in-graph history, ≤ 1,000 transactions) |
| --- | --- | --- |
| income (coins paid to the address) | `tgt_received` | signed log1p of the target's total received satoshi (`x[target, 1]` of the cached record) |
| neighbors (transactions with the address as an output) | `tgt_recv_deg` | number of transactions paying the target (edges tx → target; one per transaction) |

- **Label.** "BitcoinHeist income/neighbours, full in-graph history, not daily windows (partial baseline)".
- **Configs.**
  - `models/tabular/hyperparams_w4_bh1_rf.json` (v_16_0, random forest)
  - `models/tabular/hyperparams_w4_bh1_hgb.json` (v_16_1, gradient boosting)
- **Setup.** Both use `training.feature_columns = ["tgt_received", "tgt_recv_deg"]` on the exported v1 matrices.
- **Leakage.** Both columns use only the target's own transactions up to its last one, so they are as-of by construction. They are valid against both named results.

## Tier 2 (full six features), separate disk-slot job after W2.3

### Definitions (Akcora et al. 2020)

Window = one UTC calendar day of block time. The CSV's `year` and `day` (day of the year) must confirm this in validation step 1.

In each window, build the directed graph transaction → output address → spending transaction, using only transactions of that window. A **starter** transaction spends at least one output created before the window.

For every address `a` that receives in the window:
- **income:** satoshi paid to `a` in the window.
- **neighbors:** number of window transactions with `a` among their outputs.
- **length:** largest number of non-starter transactions on a path from a starter to `a`.
- **weight:** each starter carries weight 1, split equally over its outputs; a transaction passes the sum of its inputs' weights on, split equally over its outputs. The weight of `a` is the sum it receives (merge behaviour).
- **count:** number of distinct starters with a path to `a`.
- **looped:** number of starters with more than one directed path to `a`.

### Implementation

1. **Shared block iterator** (C9: only this module is shared with W2.3): ordered REST fetch of `/rest/block` + `/rest/spenttxouts`, chunked checkpoints, and resume, as in `data/models/v7/chain_degree.py` and `index/block_scan._fetch_block`.
   - **Needed extension:** `utils/bitcoin_codec.parse_block` skips the input outpoints (`offset += 36`). The DAG needs `(prev txid, vout)` per input and `txid()` per transaction. This is a small, additive codec change (owner to agree with W2).
2. **Per-day job (parallel, one worker per day).** Fetch the day's blocks in order; within a block, transaction order is topological.
   - Map each output (txid, vout) to (address, value).
   - A transaction is a starter if any input's prev txid is not a window transaction.
   - Forward DP in block order gives weight and length (per output, then per address).
   - count and looped are computed only for the **target addresses active that day**. Run a backward search from each target's paying transactions to the starters. When a starter is reached along more than one path, it counts toward looped.
3. **Range and targets.**
   - Range: blocks of 2013-01-01 → the dataset end block 975,359.
   - Targets: the 351,501 graph addresses.
   - Only days up to the graph's `last_block` (graph_meta) are used, so the features stay as-of.
4. **Aggregation per graph.** Mean and max of the six features over the target's active days (12 columns), plus the number of active days. Year and day are excluded.
   - Written as `bh_<split>.npz` (names, columns, X) next to the exported matrices.
   - `train_tabular` reads it directly: feature sets outside `features.py` carry their own column list.
   - Models: RF and HGB, as for Tier 1.

### Cost

- 2–3 dev days.
- 5–15 h disk slot: one ordered pass over ≈ 760k blocks. Earlier REST passes ran at 65–140 blocks/s, so the decoding alone takes 2–3 h; the per-day DAG and backward searches account for the rest.
- RAM: ≤ ~3 GB per day-worker. Never next to a GNN or the W2.3 pass (same HDD as `cache_v4`; bitcoind datadir `/mnt/mydrive/bitcoin/data`).

### CSV validation plan (before the full pass)

`data/BitcoinHeistData.csv` has no header. Columns: address, year, day, length, weight, count, looped, neighbors, income, label. It covers 2011–2018.

1. **Window check.** For 20 random CSV rows of 2016–2017, compute income and neighbors under three windows: UTC day, 24 h from the first block of the day, and day-of-year by local block time. Keep the window that matches.
2. **Feature check.** On ≈ 30 days spread over 2013–2018, compute all six features for every CSV address of those days. Include all matched dataset addresses (2,618 test + 2,859 validation graphs appear in the CSV) and a random sample of white rows.
3. **Acceptance.**
   - income, neighbors, count, looped, length: exact match on ≥ 99% of rows.
   - weight: relative error ≤ 1e-6 on ≥ 99%.
   - Mismatch rates are reported per feature.
   - If a definition does not match, fix it on these days before running the full pass. If it cannot be matched, report the feature as "re-implemented, differs from the published CSV on x% of rows".
4. **Sanity.** Our per-day features for BitcoinHeist-labelled anomalies of 2016–2017 reproduce the CSV rows' values for the same (address, year, day).
