# Common brief for the plan cross-validation (read-only audit)

You are one of five auditors checking a research run plan against the REAL repository before any
training starts. Repository: /home/sempai/Projects/validation-model (branch fix/dataset-processing,
HEAD 80439c2; tag paper-baseline-2026-12 = 531a763 = frozen training code, checked out read-only at
/home/sempai/Projects/vm-frozen).

Read first, completely: paper_run/Run plan.md (the plan; §1 ground rules, §2 infra, §3 W1, §4 W5 harness,
§5 W2, §6 W3, §7 W4, §8 W5 main, §9 reports, §10 budget/order/cut list, §11 gates). Also relevant:
paper_run/Paper.md (the paper draft whose numbers are re-validated; CHECK comments in it),
paper_run/Review 2026-12-05.md, paper_run/Review 2026-12-05 round 2.md, paper_run/TODO.md, runs/DECISIONS.md.
Project history notes (what was run, where outputs live): /home/sempai/.claude/projects/-home-sempai-Projects-validation-model/memory/*.md
(start with v8-node-chain.md, v7-counterparty.md, project-docs.md).

Facts already established by the orchestrator:
- Python env: /home/sempai/miniconda3/envs/dao/bin/python (torch 2.13 cu130, PyG 2.8, Python 3.14). Tests: `python -m unittest discover -s tests -p "test_*.py"` (115 pass).
- Code: cli.py (typer commands train-gat, test-gat, tune-threshold, train-tabular, ensemble, family-holdout, audit-split, build-cache ...),
  dataset/ (graph_cache.py, node_chain.py, split.py, group_split.py), models/gnn/{gine,encoder(SAGE+AE),gat,gcn,sage},
  models/tabular, models/ensemble/*.json (ensemble configs), evaluation/ (ensemble.py, families.py, holdout.py, audit.py, time_match.py),
  index/ (block scan, labels), utils/features.py. Research scripts per version live under data/models/v2..v8/ (data/ is gitignored;
  .py/.sh there were force-added to git). Most run scripts hard-code `cd /home/sempai/Projects/validation-model` and use relative ./data paths.
- Data: data/assets/v2 -> /mnt/mydrive/validation-model/v2 (split_v4 = folders train/valid/test of .gexf, 263,219 / 44,482 / 43,800;
  prune.pkl; split_report.json; chain_features/ with node_chain_v1.npy, node_chain_asof_v1.npy (+_index.npz), chain_degree_v1/v2.npz, chain_asof_v1.npz).
  Graph cache: /mnt/mydrive/validation-model/cache_v4/v1_fanout100_seed42 (515k .pt files). Node-chain chunks: /mnt/mydrive/validation-model/v8_node_chain.
  Labels: data/external/. Model outputs: data/models/<version>/... e.g. data/models/v8/gine/v_12_0/{best.pt,scores_valid.npz,scores_test.npz,threshold.jsonl,test.jsonl},
  data/models/v8/ensemble/e_8_{0,1,2}/, data/models/v8/gine_asof/v_12_1/ (as-of GINE, 23 epochs, resuming now).
- bitcoind REST at 127.0.0.1:8332 (at ~977k blocks, syncing; dataset end block 975,359). Root disk has only ~9 GB free; /mnt/mydrive has 685 GB.
- One GPU (RTX 4070 12 GB), 12 CPU cores, 30 GB RAM. Training is HDD-I/O-bound.
- GPU and disk-heavy jobs go ONLY through a serial queue (runs/gpu_queue.txt, runner scripts/queue_runner.py, systemd user unit paper-queue).
  Right now it runs a v_12_1 checkpoint check, then the GINE as-of resume.

HARD RULES FOR YOU (audit only):
- Read-only. Do not edit or create any file except your findings file named in your task. Do not commit. Do not touch runs/gpu_queue.txt.
- Do not use the GPU. Do not start training, scoring or long jobs. Small CPU checks (load a JSON/npz/pkl, count rows,
  print a model's parameter count on CPU from a config) are fine if they take < 2 min and < 4 GB RAM.
- A GNN is training on the HDD: do NOT walk, find, du, ls -R or read the big directories on /mnt/mydrive (split folders, cache_v4, v8_node_chain, graphs, scan*).
  Reading single small files there (split_report.json, a single .npz index) is fine; listing a directory name with `ls -d` is fine.
- Every claim needs evidence: file:line, a command output, or a file path. Say "not verified" when you could not check.

Write your findings as Markdown to the file named in your task, with these sections:
1. Summary (5-10 lines: verdict on your part of the plan: OK / needs changes / infeasible parts).
2. Plan items that are wrong or infeasible given the real repository (plan §ref -> problem -> evidence -> proposed change, concrete replacement text).
3. Missing files, predictions or code (what the plan assumes exists but does not; what must be written).
4. Revised time estimates (GPU h, CPU h, disk-slot h) per item, with the basis.
5. Dependencies on other workstreams (needs X from Wn; provides Y to Wm).
6. Answers you could already establish (CHECK items or W1 facts you found on the way, with evidence) — helps W1.
7. Questions only the author can answer.
Keep it factual and compact (aim for 150-400 lines). Your final message should be a 10-line summary and the path of your file.
