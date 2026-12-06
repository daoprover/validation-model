# GPU / disk-slot queue (updated 2026-12-06T16:17:33+02:00)

| # | run_id | class | workstream | purpose | status |
| --- | --- | --- | --- | --- | --- |
| 1 | chk_v_12_1_ckpt_20261205 | gpu | W0 | checkpoint integrity of GINE as-of v_12_1 (plan 2.2): last.pt keys, best.pt re-scored on validation = 0.8283 | done |
| 2 | gine_v_12_1_s42_20261205 | gpu | W2.1 | resume GINE as-of v_12_1 (approx as-of node table) from epoch 23 to early stop; train only, scoring via W5 harness | done |
| 3 | meta_w1_20261205 | disk | W1 | meta pass (C17/C21/C5): runs/graph_meta.npz, feature-matrix export, record heights, counterparties, per-split Louvain, white batches | skipped |
| 4 | meta_w1b_20261205 | disk | W1 | meta pass (C17/C21/C5): runs/graph_meta.npz, float64 feature export, record heights, counterparties, Louvain all splits, white batches | done |
| 5 | ident_gine_v_12_0_w2_20261206 | gpu | W5/C38 | re-score identity: GINE v_12_0 validation with dev code = stored | failed |
| 6 | score_gine_v_12_1_w2_20261206 | gpu | W2.1/W2.2 | score v_12_1 (approx table) + reliance check (mean-replace rate/recv) | failed |
| 7 | gine2024_v_13_1_s42_20261206 | gpu | W4.1b | 2024 GINE (b): literal 2024 net, typed_chain tip, Adam 1e-4; train + score | failed |
| 8 | exact_asof_pass_20261206 | disk | W2.3 | exact as-of pass: per-address counters at each graph's end height; exact node table, v4a/v5a; export | done |
| 9 | ident_frozen_gine_v_12_0_20261206 | gpu | W5/C38 | identity stage 2: frozen re-score of GINE v_12_0 validation vs stored and vs dev re-score (GPU non-determinism vs code change) | done |
| 10 | score_gine_v_12_1_w2_r2_20261206 | gpu | W2.1/W2.2 | score v_12_1 (approx table) + reliance check (mean-replace rate/recv) (re-queued: the first attempt was blocked by the identity guard) | done |
| 11 | score_exact_w2_20261206 | gpu | W2.3 | score v_12_1, GINE v_12_0, SAGE+AE v_12_0 on the exact table | done |
| 12 | gine2024_v_13_1_s42_r2_20261206 | gpu | W4.1b | 2024 GINE (b): literal 2024 net, typed_chain tip, Adam 1e-4; train + score (re-queued: the first attempt was blocked by the identity guard) | failed |
| 13 | gine_v_12_2_s42_20261206 | gpu | W2.3/0.4 | GINE as-of retrained on the exact table (decision 0.4 material: val AP 0.8469 -> 0.8405); train + score | **running** |
| 14 | sage_ae_v_12_2_s42_20261206 | gpu | W2.4 | SAGE+AE as-of (exact table); train + score | queued |
| 15 | gine2024_v_13_1_s42_r3_20261206 | gpu | W4.1b | 2024 GINE (b): literal 2024 net, typed_chain tip, Adam 1e-4; train + score (r3: preempted at epoch 6 so the as-of networks run first; resumes from last.pt) | queued |
| 16 | gine2024_v_13_0_s42_20261206 | gpu | W4.1a | 2024 GINE (a): address projection, thesis features; train + score | queued |
| 17 | gine_v_12_0_s43_20261206 | gpu | W3.1 | tip seed 43: gine v_12_0 (frozen code); train + score | queued |
| 18 | sage_ae_v_12_0_s43_20261206 | gpu | W3.1 | tip seed 43: sage_ae v_12_0 (frozen code); train + score | queued |
| 19 | gine_v_12_0_s44_20261206 | gpu | W3.1 | tip seed 44: gine v_12_0 (frozen code); train + score | queued |
| 20 | sage_ae_v_12_0_s44_20261206 | gpu | W3.1 | tip seed 44: sage_ae v_12_0 (frozen code); train + score | queued |
| 21 | gine_v_14_0_s42_20261206 | gpu | W4.5i | placement (i): node statistics shuffled within graph, tip table; train + score | queued |
| 22 | gine_v_14_1_s42_20261206 | gpu | W4.5ii | placement (ii): typed nodes + graph-level v5 (frozen code); train + score | queued |
