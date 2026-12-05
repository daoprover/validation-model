# GPU / disk-slot queue (updated 2026-12-05T23:07:40+02:00)

| # | run_id | class | workstream | purpose | status |
| --- | --- | --- | --- | --- | --- |
| 1 | chk_v_12_1_ckpt_20261205 | gpu | W0 | checkpoint integrity of GINE as-of v_12_1 (plan 2.2): last.pt keys, best.pt re-scored on validation = 0.8283 | done |
| 2 | gine_v_12_1_s42_20261205 | gpu | W2.1 | resume GINE as-of v_12_1 (approx as-of node table) from epoch 23 to early stop; train only, scoring via W5 harness | **running** |
