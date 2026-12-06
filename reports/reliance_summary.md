# Reliance check and decision 0.4: summary for the paper

Source: `reports/decision_0_4.json`. Every number is validation AP of single networks with fixed weights; no test score was used.

## Numbers

**GINE as-of (v_12_1).** Trained on the approximate as-of table, then scored on validation with modified tables.

| Node statistics at scoring time | Validation AP | Change |
| --- | --- | --- |
| Approximate as-of table (as trained) | 0.8469 | — |
| Activity rate replaced by its mean | 0.7519 | −0.095 |
| Receive share replaced by its mean | 0.8428 | −0.004 |
| Rate and receive share replaced by their means | 0.7371 | −0.110 |
| Exact as-of table (W2.3 pass) | 0.8405 | **−0.0064** |

Under decision 0.4 (threshold 0.003), the change to the exact table is **material**. GINE is therefore retrained on the exact table (v_12_2), and every headline as-of network uses the exact table (C32).

**Tip-trained networks (v_12_0), descriptive.** Validation AP on the exact as-of table:
- GINE: 0.8003 (0.8531 on its own tip table, −0.053);
- SAGE+AE: 0.7986 (0.8458 on tip, −0.047).

## Paste-ready text (§8.6)

> The approximate as-of statistics keep each counterparty's tip activity rate and receive share, so they can carry later information. A network trained on them depends on the rate: replacing it by its mean lowers validation AP from 0.847 to 0.752, while the receive share barely matters (0.843). Scored with exact as-of statistics, counted at each graph's own height by a separate pass over the chain, the same network loses 0.006 validation AP. This exceeds our pre-registered materiality threshold of 0.003, so the as-of networks in the fresh-address result are retrained on the exact statistics. Networks trained on tip statistics lose about 0.05 validation AP on the exact as-of statistics (GINE 0.853 → 0.800, SAGE+AE 0.846 → 0.799). They depend on information from after the graph's own time and are reported only for judging past addresses.

## Caveats

- The test-time as-of numbers in Table 13 (0.778 / 0.799) are on the *approximate* table and on test. They stay as published. The exact-table counterparts above are on validation.
- The fresh-address result must quote the retrained exact-table networks (v_12_2 and its SAGE+AE twin), not v_12_1.
