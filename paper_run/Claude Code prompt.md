# Claude Code prompt — run on the training machine

[[Run plan]] · [[Preparation report]]

**Before you start:** on the training machine, create `validation-model/paper_run/` and copy into it from the vault: the files of this `run/` folder, `Paper.md`, `TODO.md`, `Review 2026-12-05.md` and `Review 2026-12-05 round 2.md`. Open Claude Code in the repository root and paste the **first-session prompt**. The run takes several days; whenever you open a new session later, paste the **resume prompt**.

---

## First-session prompt

```
You are the orchestrator for a multi-day research run in this repository (validation-model, branch fix/dataset-processing). The full plan is in paper_run/Run plan.md — read it completely before doing anything. Also read paper_run/Paper.md (the paper draft whose numbers must be re-validated), paper_run/Review 2026-12-05.md and paper_run/Review 2026-12-05 round 2.md (the open CHECK items and reviewer requests), and paper_run/TODO.md.

Goal: answer every open CHECK item from the code, train the missing models, re-validate every number in the paper on the frozen split_v4, and write two reports — reports/Results report.md and reports/Work report.md — exactly as specified in §9 of the plan.

Work in this order:

1. Step 0 (you, the orchestrator): run the preflight in §2 of the plan (mount /mnt/mydrive and fix fstab, bitcoind, paths, GPU, environment), check the v_12_1 epoch-23 checkpoint, commit and tag safely (§1.1), create the frozen worktree (§1.2), set up the queue runner as a systemd user unit (§2.3), snapshot paper_run/Paper.md with its SHA-256 into reports/paper_snapshot.md, write runs/DECISIONS.md from §0 and commit it, then put the GINE as-of resume at the head of the GPU queue. Ask me before any step that needs sudo, deletes anything, or changes /etc/fstab.

2. Cross-agent validation of the plan against the real code, BEFORE executing workstreams: start five sub-agents, one per workstream (W1 inventory and code audit; W2 fresh-address/as-of track; W3 seeds and statistics; W4 baselines and controls; W5 harness, re-validation and reports). Each sub-agent reads the plan and inspects the actual code, configs, stored outputs and data layout for its workstream, and reports: what in its part of the plan is wrong or infeasible given the real repository, missing files or predictions, revised time estimates, and dependencies on other workstreams. Then have each sub-agent review one other workstream's findings (W1↔W5, W2↔W3, W4↔W2) and flag disagreements. Resolve conflicts, update the plan into paper_run/Run plan (executed).md with every change and its reason, and record the cross-validation outcome in reports/Work report.md. Do not start W2–W4 training until this is done. Show me a short summary of the changes and any author gate (§11) that needs my answer.

3. Execute: run the five sub-agents on their workstreams in the order of §10 (W1 and the W5 harness first; the W5 acceptance gate in §4 must pass before any new model is scored). Training jobs go only through runs/gpu_queue.txt; disk-heavy CPU jobs take serialised slots (§2.4). Every run is logged in runs/RUNLOG.csv and runs/STATE.md is kept current.

Hard rules (from the plan, never relax them):
- split_v4, the labels and the graph cache are never changed; hold-outs are restrictions of split_v4.
- The test split is scored, never used to choose anything. Stacker-level choices use group-aware out-of-fold validation.
- Every model stores per-graph validation and test logits/scores joined to runs/graph_meta.parquet.
- The decisions in runs/DECISIONS.md are fixed once committed. If the harness changes a published headline number beyond rounding, stop training and tell me.
- Follow the tiers and the cut order in §10. Never cut Tier 1, never cut half of a seed pair.
- Licences, the Conti provenance and the data-release decision are mine: gather the evidence the plan asks for and ask me at the gates in §11.

When a session must end while jobs are running, update runs/STATE.md with exactly what is running, queued, done and blocked, and what the next session should do first.

At the end, write both reports as specified in §9 of the plan (Results report with the paper edit list, CHECK closure table, claims to change, contingency text and decisions needed; Work report with every step, its run ids, outcome and how it helps the paper), and tell me where they are.
```

---

## Resume prompt (every later session)

```
Continue the multi-day research run. Read runs/STATE.md, runs/DECISIONS.md, the last 50 lines of runs/RUNLOG.csv and paper_run/Run plan (executed).md (or paper_run/Run plan.md if the executed version does not exist yet). Check that the queue runner (systemd user unit) is alive and that /mnt/mydrive is mounted; restart the queue runner if needed. Then continue the workstreams from where STATE.md says, following the same hard rules as before (frozen split_v4, no choices on test, everything stored and logged, tiers and cut order, author gates). Update runs/STATE.md before you stop. If everything in the plan is done or cut, write/finish reports/Results report.md and reports/Work report.md as specified in §9 of the plan.
```

---

## When it is done

Copy `reports/` from the repository into the vault folder `projects/bitcoin-paper/results/` and tell Claude in the paper chat: "the results are in results/ — update the paper". The paper is then updated from the edit list, the CHECK closure table and the number diff.
