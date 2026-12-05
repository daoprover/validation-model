# Review 2026-12-05, round 2 (four models)

[[Paper]] · [[Review 2026-12-05]] · [[TODO]]

The same full validation was run independently on four models: Fable, Opus, Sonnet and Haiku. Each checked every number against the notes doc, report, log and 2024 thesis, every interpretive claim, internal consistency, §3 and the citations (with web checks of the cited papers), and regressions from round 1. The version before these fixes is `drafts/Paper-before-round2.md`.

## Verdicts

| Model | Verdict | Wrong numbers found | Notes |
| --- | --- | --- | --- |
| Sonnet | minor fixes | none | recomputed every number in §1–§10 |
| Fable | minor fixes | none | most findings on wording and attribution |
| Opus | minor fixes | none | most web checks of §3 papers |
| Haiku | major fixes | none | only model to catch the Vassallo and licence-rule issues; one false alarm (Chainalysis 2024 figure) |

No model found a wrong project number. All four confirmed the arithmetic (operating point, review band, base-rate precision, shares, table sums).

## Applied

**Found by all four models**
- §3: the sender shortcut holds for Elliptic2 only, not Elliptic++ (text and Table 1).
- §3: Maganti 2026 — a random forest (F1 0.821) beats GCN, GraphSAGE and GAT (≤ 0.689); EvolveGCN was not rerun under the strict protocol.
- Abstract: "node placement was the largest model-side gain" contradicted Table 11 → +0.037 ensemble AP over three steps; for a single network node inputs help far more than a graph-level degree summary.
- Table 3: "Hard whites" left over → service-related whites.

**Found by three models**
- §4.2: as-of versions exist only for chain degree (v4a) and the node statistics, not set v5.
- §9.3: the 25% share is exchange customers alone.
- §1: Hasan et al. trained on 108 malicious + 200,000 normal (subsampled from ~30 million).
- §1: the 2024 thesis "accuracy 0.83" is inconsistent with its own per-class table (implies ~0.80) → only per-class F1 quoted.
- §1: Pham and Lee build user and transaction graphs; they do not learn from topology (k-means confirmed; CHECK closed).
- Placement vs content confound now stated in the abstract, contribution 7 and the conclusion.

**Found by one or two models, verified**
- §3: Vassallo et al. compare tree ensembles (boosting beats random forest), not graph models.
- §3: Liang et al. 0.291 is the full leakage-resistant pipeline; temporal split alone gives 0.257.
- §3: Cable et al. 2024 — clustering from public seeds finds nearly four times the catalogued payments (> US$900M).
- §5.2: the licence rule contradicted Real-CATS use → exception stated, marked for your decision.
- §8: "without future information" left in ^x1 and the §8.6 heading; ^x15 overclaimed.
- §8.1: sets v2–v3 are behavioural features, not graph shape.
- §8.2: giveaway scams 0.403 vs 0.329 (SAGE+AE) and 0.267 (GINE); seed-spread wording; "precision at fixed recall" → recall at fixed false-alarm rates.
- §8.3: random-baseline AP definition; §8.4: comparisons in ^x10 and the baseline in ^x11 made explicit; 71% of *nodes*.
- §9.1: GINE was added at the D3 step (scored below SAGE+AE), so "no layer changed" was wrong; Locky claim for D3 removed (not in sources).
- Table 14: strong family balancing helped GCN.
- §6.4: F0.5 wording matches the formula.
- [@mohamad] now cited for terrorist financing only.
- Contribution 5 and abstract: operating point and "one training seed per network" stated.
- Requirement labels R1–R6 now defined when first used in §3; early references to Tables 11 and 14 in §7 replaced by section references.
- Table 1: Ransomwhere 10,454 addresses (from Cable et al. 2024; verify for the version used).
- References: sender2026 author (M. N. Uddin); notes for Šafář, Liang and Maganti corrected.

## Not applied

- Haiku: "the 2024 Chainalysis figure should be 58.8 billion". Chainalysis's own page gives the revised 2024 estimate as US$57.2 billion; its "162% increase" does not match its own numbers. The paper's figure is correct and unchanged.

## New CHECK items for you

- [ ] e_6_1 members: one v4a tree model replacing two v4 models? (Table 13)
- [ ] Strong family balancing on D1 picked epochs by macro family AP — on which split?
- [ ] Real-CATS without a stated licence: keep for research use, or drop?
- [ ] Ransomwhere count for the version you used (Table 1)
- [ ] Where the miner whites come from, and how pool and coinbase outputs are excluded (§5.2)
