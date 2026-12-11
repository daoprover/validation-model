# GPU / disk-slot queue (updated 2026-12-11T10:10:18+02:00 by lane A)

| # | run_id | lane | class | workstream | purpose | status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | chk_v_12_1_ckpt_20261205 | A | gpu | W0 | checkpoint integrity of GINE as-of v_12_1 (plan 2.2): last.pt keys, best.pt re-scored on validation = 0.8283 | done |
| 2 | gine_v_12_1_s42_20261205 | A | gpu | W2.1 | resume GINE as-of v_12_1 (approx as-of node table) from epoch 23 to early stop; train only, scoring via W5 harness | done |
| 3 | meta_w1_20261205 | A | disk | W1 | meta pass (C17/C21/C5): runs/graph_meta.npz, feature-matrix export, record heights, counterparties, per-split Louvain, white batches | skipped |
| 4 | meta_w1b_20261205 | A | disk | W1 | meta pass (C17/C21/C5): runs/graph_meta.npz, float64 feature export, record heights, counterparties, Louvain all splits, white batches | done |
| 5 | ident_gine_v_12_0_w2_20261206 | A | gpu | W5/C38 | re-score identity: GINE v_12_0 validation with dev code = stored | failed |
| 6 | score_gine_v_12_1_w2_20261206 | A | gpu | W2.1/W2.2 | score v_12_1 (approx table) + reliance check (mean-replace rate/recv) | failed |
| 7 | gine2024_v_13_1_s42_20261206 | A | gpu | W4.1b | 2024 GINE (b): literal 2024 net, typed_chain tip, Adam 1e-4; train + score | failed |
| 8 | exact_asof_pass_20261206 | A | disk | W2.3 | exact as-of pass: per-address counters at each graph's end height; exact node table, v4a/v5a; export | done |
| 9 | ident_frozen_gine_v_12_0_20261206 | A | gpu | W5/C38 | identity stage 2: frozen re-score of GINE v_12_0 validation vs stored and vs dev re-score (GPU non-determinism vs code change) | done |
| 10 | score_gine_v_12_1_w2_r2_20261206 | A | gpu | W2.1/W2.2 | score v_12_1 (approx table) + reliance check (mean-replace rate/recv) (re-queued: the first attempt was blocked by the identity guard) | done |
| 11 | score_exact_w2_20261206 | A | gpu | W2.3 | score v_12_1, GINE v_12_0, SAGE+AE v_12_0 on the exact table | done |
| 12 | gine2024_v_13_1_s42_r2_20261206 | A | gpu | W4.1b | 2024 GINE (b): literal 2024 net, typed_chain tip, Adam 1e-4; train + score (re-queued: the first attempt was blocked by the identity guard) | failed |
| 13 | gine_v_12_2_s42_20261206 | A | gpu | W2.3/0.4 | GINE as-of retrained on the exact table (decision 0.4 material: val AP 0.8469 -> 0.8405); train + score | done |
| 14 | sage_ae_v_12_2_s42_20261206 | A | gpu | W2.4 | SAGE+AE as-of (exact table); train + score | done |
| 15 | gine2024_v_13_1_s42_r3_20261206 | A | gpu | W4.1b | 2024 GINE (b): literal 2024 net, typed_chain tip, Adam 1e-4; train + score (r3: preempted at epoch 6 so the as-of networks run first; resumes from last.pt) | done |
| 16 | gine2024_v_13_0_s42_20261206 | A | gpu | W4.1a | 2024 GINE (a): address projection, thesis features; train + score | skipped |
| 17 | gine_v_12_0_s43_20261206 | A | gpu | W3.1 | tip seed 43: gine v_12_0 (frozen code); train + score | skipped |
| 18 | sage_ae_v_12_0_s43_20261206 | A | gpu | W3.1 | tip seed 43: sage_ae v_12_0 (frozen code); train + score | skipped |
| 19 | gine_v_12_0_s44_20261206 | A | gpu | W3.1 | tip seed 44: gine v_12_0 (frozen code); train + score | skipped |
| 20 | sage_ae_v_12_0_s44_20261206 | A | gpu | W3.1 | tip seed 44: sage_ae v_12_0 (frozen code); train + score | skipped |
| 21 | gine_asof_v_12_2_s43_20261208 | A | gpu | W2.8/0.2 | as-of seed 43 of the fresh-address result e_8_5 (gine_asof, exact table); train + score | skipped |
| 22 | sage_ae_asof_v_12_2_s43_20261208 | A | gpu | W2.8/0.2 | as-of seed 43 of the fresh-address result e_8_5 (sage_ae_asof, exact table); train + score | skipped |
| 23 | gine_asof_v_12_2_s44_20261208 | A | gpu | W2.8/0.2 | as-of seed 44 of the fresh-address result e_8_5 (gine_asof, exact table); train + score | skipped |
| 24 | sage_ae_asof_v_12_2_s44_20261208 | A | gpu | W2.8/0.2 | as-of seed 44 of the fresh-address result e_8_5 (sage_ae_asof, exact table); train + score | skipped |
| 25 | gine_v_14_0_s42_20261206 | A | gpu | W4.5i | placement (i): node statistics shuffled within graph, tip table; train + score | skipped |
| 26 | gine_v_14_1_s42_20261206 | A | gpu | W4.5ii | placement (ii): typed nodes + graph-level v5 (frozen code); train + score | skipped |
| 27 | ident_ssd_gine_v_12_0_20261208 | A | gpu | C38/SSD | identity: SSD cache copy verified and GINE v_12_0 validation re-scored from the SSD = stored (atol 1e-5, |dAP| <= 1e-6) | skipped |
| 28 | gine2024_v_13_0_s42_20261206_ssd | A | gpu | W4.1a | 2024 GINE (a): address projection, thesis features; train + score [SSD cache copy, tag w3c] | skipped |
| 29 | gine_v_12_0_s43_20261206_ssd | A | gpu | W3.1 | tip seed 43: gine v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] | skipped |
| 30 | sage_ae_v_12_0_s43_20261206_ssd | A | gpu | W3.1 | tip seed 43: sage_ae v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] | skipped |
| 31 | gine_v_12_0_s44_20261206_ssd | A | gpu | W3.1 | tip seed 44: gine v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] | skipped |
| 32 | sage_ae_v_12_0_s44_20261206_ssd | A | gpu | W3.1 | tip seed 44: sage_ae v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] | skipped |
| 33 | gine_asof_v_12_2_s43_20261208_ssd | B | gpu | W2.8/0.2 | as-of seed 43 of the fresh-address result e_8_5 (gine_asof, exact table); train + score [SSD cache copy, tag w3c] | skipped |
| 34 | sage_ae_asof_v_12_2_s43_20261208_ssd | B | gpu | W2.8/0.2 | as-of seed 43 of the fresh-address result e_8_5 (sage_ae_asof, exact table); train + score [SSD cache copy, tag w3c] | skipped |
| 35 | gine_asof_v_12_2_s44_20261208_ssd | B | gpu | W2.8/0.2 | as-of seed 44 of the fresh-address result e_8_5 (gine_asof, exact table); train + score [SSD cache copy, tag w3c] | skipped |
| 36 | sage_ae_asof_v_12_2_s44_20261208_ssd | B | gpu | W2.8/0.2 | as-of seed 44 of the fresh-address result e_8_5 (sage_ae_asof, exact table); train + score [SSD cache copy, tag w3c] | skipped |
| 37 | gine_v_14_0_s42_20261206_ssd | B | gpu | W4.5i | placement (i): node statistics shuffled within graph, tip table; train + score [SSD cache copy, tag w3c] | skipped |
| 38 | gine_v_14_1_s42_20261206_ssd | B | gpu | W4.5ii | placement (ii): typed nodes + graph-level v5 (frozen code); train + score [SSD cache copy, tag w3c] | skipped |
| 39 | gine2024_v_13_0_s42_20261206_hdd | A | gpu | W4.1a | 2024 GINE (a): address projection, thesis features; train + score [back on the HDD cache: the SSD copy failed, ntfs3 directory-index error] | skipped |
| 40 | gine_v_12_0_s43_20261206_hdd | A | gpu | W3.1 | tip seed 43: gine v_12_0 (frozen code); train + score [back on the HDD cache: the SSD copy failed, ntfs3 directory-index error] | skipped |
| 41 | sage_ae_v_12_0_s43_20261206_hdd | A | gpu | W3.1 | tip seed 43: sage_ae v_12_0 (frozen code); train + score [back on the HDD cache: the SSD copy failed, ntfs3 directory-index error] | skipped |
| 42 | gine_v_12_0_s44_20261206_hdd | A | gpu | W3.1 | tip seed 44: gine v_12_0 (frozen code); train + score [back on the HDD cache: the SSD copy failed, ntfs3 directory-index error] | skipped |
| 43 | sage_ae_v_12_0_s44_20261206_hdd | A | gpu | W3.1 | tip seed 44: sage_ae v_12_0 (frozen code); train + score [back on the HDD cache: the SSD copy failed, ntfs3 directory-index error] | skipped |
| 44 | gine_asof_v_12_2_s43_20261208_hdd | A | gpu | W2.8/0.2 | as-of seed 43 of the fresh-address result e_8_5 (gine_asof, exact table); train + score [back on the HDD cache: the SSD copy failed, ntfs3 directory-index error] | skipped |
| 45 | sage_ae_asof_v_12_2_s43_20261208_hdd | A | gpu | W2.8/0.2 | as-of seed 43 of the fresh-address result e_8_5 (sage_ae_asof, exact table); train + score [back on the HDD cache: the SSD copy failed, ntfs3 directory-index error] | skipped |
| 46 | gine_asof_v_12_2_s44_20261208_hdd | A | gpu | W2.8/0.2 | as-of seed 44 of the fresh-address result e_8_5 (gine_asof, exact table); train + score [back on the HDD cache: the SSD copy failed, ntfs3 directory-index error] | skipped |
| 47 | sage_ae_asof_v_12_2_s44_20261208_hdd | A | gpu | W2.8/0.2 | as-of seed 44 of the fresh-address result e_8_5 (sage_ae_asof, exact table); train + score [back on the HDD cache: the SSD copy failed, ntfs3 directory-index error] | skipped |
| 48 | gine_v_14_0_s42_20261206_hdd | A | gpu | W4.5i | placement (i): node statistics shuffled within graph, tip table; train + score [back on the HDD cache: the SSD copy failed, ntfs3 directory-index error] | skipped |
| 49 | gine_v_14_1_s42_20261206_hdd | A | gpu | W4.5ii | placement (ii): typed nodes + graph-level v5 (frozen code); train + score [back on the HDD cache: the SSD copy failed, ntfs3 directory-index error] | skipped |
| 50 | ident_ssd2_gine_v_12_0_20261208 | A | gpu | C38/SSD | identity: SSD cache copy verified and GINE v_12_0 validation re-scored from the SSD = stored (atol 1e-5, |dAP| <= 1e-6) [r2: cache on the ext4 SSD] | done |
| 51 | gine2024_v_13_0_s42_20261206_ssd2 | A | gpu | W4.1a | 2024 GINE (a): address projection, thesis features; train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] | done |
| 52 | gine_v_12_0_s43_20261206_ssd2 | A | gpu | W3.1 | tip seed 43: gine v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] | failed |
| 53 | sage_ae_v_12_0_s43_20261206_ssd2 | A | gpu | W3.1 | tip seed 43: sage_ae v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] | failed |
| 54 | gine_v_12_0_s44_20261206_ssd2 | A | gpu | W3.1 | tip seed 44: gine v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] | failed |
| 55 | sage_ae_v_12_0_s44_20261206_ssd2 | A | gpu | W3.1 | tip seed 44: sage_ae v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] | failed |
| 56 | gine_asof_v_12_2_s43_20261208_ssd2 | B | gpu | W2.8/0.2 | as-of seed 43 of the fresh-address result e_8_5 (gine_asof, exact table); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] | done |
| 57 | sage_ae_asof_v_12_2_s43_20261208_ssd2 | B | gpu | W2.8/0.2 | as-of seed 43 of the fresh-address result e_8_5 (sage_ae_asof, exact table); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] | done |
| 58 | gine_asof_v_12_2_s44_20261208_ssd2 | B | gpu | W2.8/0.2 | as-of seed 44 of the fresh-address result e_8_5 (gine_asof, exact table); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] | done |
| 59 | sage_ae_asof_v_12_2_s44_20261208_ssd2 | B | gpu | W2.8/0.2 | as-of seed 44 of the fresh-address result e_8_5 (sage_ae_asof, exact table); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] | done |
| 60 | gine_v_14_0_s42_20261206_ssd2 | B | gpu | W4.5i | placement (i): node statistics shuffled within graph, tip table; train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] | done |
| 61 | gine_v_14_1_s42_20261206_ssd2 | B | gpu | W4.5ii | placement (ii): typed nodes + graph-level v5 (frozen code); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] | done |
| 62 | gine_v_12_0_s43_20261206_ssd3 | A | gpu | W3.1 | tip seed 43: gine v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] [r3: after CUDA OOM next to an as-of network] | done |
| 63 | sage_ae_v_12_0_s43_20261206_ssd3 | A | gpu | W3.1 | tip seed 43: sage_ae v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] [r3: after CUDA OOM next to an as-of network] | done |
| 64 | gine_v_12_0_s44_20261206_ssd3 | A | gpu | W3.1 | tip seed 44: gine v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] [r3: after CUDA OOM next to an as-of network] | done |
| 65 | sage_ae_v_12_0_s44_20261206_ssd3 | A | gpu | W3.1 | tip seed 44: sage_ae v_12_0 (frozen code); train + score [SSD cache copy, tag w3c] [r2: cache on the ext4 SSD] [r3: after CUDA OOM next to an as-of network] | done |
| 66 | gine_v_12_0_s43c_20261211 | A | gpu | W3.1 | tip seed 43: gine v_12_0 (frozen code, configs w3e); train + score [clean retrain from scratch, new run dir; fails if any epoch skipped batches] | **running** |
| 67 | gine_v_12_0_s44c_20261211 | B | gpu | W3.1 | tip seed 44: gine v_12_0 (frozen code, configs w3e); train + score [clean retrain from scratch, new run dir; fails if any epoch skipped batches] | **running** |
| 68 | sage_ae_v_12_0_s44c_20261211 | A | gpu | W3.1 | tip seed 44: sage_ae v_12_0 (frozen code, configs w3e); train + score [clean retrain from scratch, new run dir; fails if any epoch skipped batches] | queued |
