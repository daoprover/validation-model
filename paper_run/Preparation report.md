# Preparation report — run plan for fixes, new models and re-validation (2026-12-05)

[[Run plan]] · [[Claude Code prompt]] · [[TODO]]

## Summary

The training, re-validation and code checks cannot run from the paper chat: the repository, the graph cache (351,501 graphs on the 3.6 TB HDD) and the 12 GB GPU are on the training machine, which this chat cannot reach, and the work needs about a week of GPU time. As agreed, the work is handed to Claude Code on the training machine. This report says what was prepared, how the plan was cross-validated, what changed because of it, and how each part helps the paper.

## What was done

1. **Collected every open item** from [[TODO]], [[Review 2026-12-05]] (round 1, ten reviewers), [[Review 2026-12-05 round 2]] (four models) and the CHECK comments in [[Paper]], and the run ids, scripts and file names from the notes doc, the experimental report and the evolution log (e.g. `v_12_0`, `v_12_1`, `node_chain_asof_v1.npy`, `build_node_chain_asof.py`, `node_chain_index.py`, the `_s43`/`_s44` members, ensembles e_3_0 … e_8_2).
2. **Checked where the work can run.** No computer is connected to this chat; the linked Mac holds only the Obsidian vault. You chose the hand-off brief.
3. **Drafted plan v0**: five workstreams (W1 code audit, W2 as-of track, W3 seeds and statistics, W4 baselines and controls, W5 re-validation and reports), ground rules, tiers.
4. **Cross-agent validation**: three independent reviewers on three models (Fable, Opus, Sonnet) checked v0 against the to-do, both review notes, the paper and the sources. All three returned *needs changes*; 75 findings in total, with strong overlap.
5. **Wrote plan v1** ([[Run plan]]) with every accepted finding, and the paste-ready prompts ([[Claude Code prompt]]). The prompt adds a **second cross-validation on the training machine**: five sub-agents check their part of the plan against the real code before any training starts, then review each other's findings.

## Cross-validation results

| Finding (agreed by) | What was wrong in v0 | Change in v1 |
| --- | --- | --- |
| As-of ensemble ladder (all 3) | e_6_1 keeps the old typed networks and has no v5 trees, so "e_8_3 vs e_8_1" mixed three differences | Ladder e_6_1 → e_6_1b → e_8_3 → e_8_4 → e_8_5 → e_8_6, each with its tip mirror (e_6_0, e_8_2, e_8_0, e_8_1); choice on out-of-fold validation |
| Headline rule (all 3) | Not fixed before results; seeds only for the tip model | §0 decisions committed before any new test score: two named results (retrospective, fresh-address), headline = seed mean ± SD, selection fallback, "material" threshold, stop rule; seeds also for the as-of networks if they become the headline |
| As-of approximation (Opus, Fable) | Under "tip count × share of lifetime", the rate column equals the tip rate and the receive share cannot change, so the as-of node table may still carry future information | Cheap check (mean-replace those columns) in Tier 1; exact block-ordered as-of pass moved to Tier 2, before SAGE+AE as-of; v5a only from exact tables |
| Split rule contradiction (all 3) | "Never change the split" vs re-drawn, temporal and source splits; re-splitting needs re-pruning and new chain tables | Hold-outs and forward-in-time are restrictions of split_v4; re-drawn splits only in separate folders, costed first, tree models only |
| Forward-in-time design (all 3) | Time confounded with families (early = ransomware, late = scams), tip features leak across the cut, no temporal validation | Cut fixed from counts beforehand; v1–v3 and v4a only; arms A/B/C; seen vs unseen families; rolling origin |
| Leave-one-source-out (all 3) | Ambiguous; WatchYourBack is a family hold-out; Ransomwhere overlaps BitcoinHeist | Defined per source via precedence; Ransomwhere-exclusive as the clean test; Real-CATS and Conti added (evidence for the licence decision) |
| Cluster bootstrap (all 3) | Cluster unit undefined; implemented too late | Connected component primary, Louvain as sensitivity, cluster sizes reported; built in the harness on days 1–2 |
| Harness first (Fable, Opus) | W5 ran last; no check that it reproduces existing numbers | Inventory of every cited run; acceptance gate (0.862 / 0.955 / 3,859 / 332, 0.836, 0.848, 0.847) before any new score |
| Infrastructure (all 3) | nohup/tmux, no drive mount, no restart handling | Preflight (mount `/mnt/mydrive`, fstab, bitcoind), checkpoint integrity check, systemd user-unit queue runner with linger, STATE.md, frozen git worktree, memory limits, disk-heavy jobs serialised |
| GPU budget (all 3) | ≈ 100 h claimed; Tier 1 ≈ 10 h too low | ≈ 160 h (≈ 7–10 days) with an explicit cut order; optional multi-model packing |
| BitcoinHeist baseline (all 3) | Four of six features need daily whole-chain windows, not 1-hop graphs | Tier 1 partial (income, neighbours, labelled); Tier 2 full daily-window block pass with the published code |
| 2024 GINE baseline (all 3) | Inputs incomplete; address-only graph undefined | Two variants: thesis inputs (address-only projection on the fly, stated rule) and thesis architecture on our inputs |
| Placement control (Opus, Fable) | Typed nodes + set v5 in the readout still differs in content | Retrain on within-graph shuffled statistics, and a readout of pooled summaries of the same statistics; raised to Tier 2 |
| Validation evidence (all 3) | In-sample stacker validation favours bigger ensembles | Group-aware 5-fold out-of-fold stacker; equivalence fallback |
| Missing items (all 3) | Hub 0.839/0.840, "1.5 hops", Table 7 details, Ransomwhere 10,454, inference time, real-data figures, figure data, calibration/Brier, base-rate curve, evasion test, sealed test set, dollar features, author decisions | All added to W1/W5 or listed as deferred with a reason; licence and provenance questions listed as author/web actions |
| Smaller fixes | 5 false-alarm rates instead of 10; incomplete membership list; ambiguous run ids; unsafe commit; checkpoint after power loss; LR/RF only on v1; Elliptic++ split | 10 rates and full metric list; all ensembles in the inventory; run-id scheme; safe commit with checksums; checkpoint check with fallback; LR/RF also on set v5; Elliptic++ temporal only or deferred |

## How this helps the paper

| Paper problem (from the reviews) | What the run produces |
| --- | --- |
| No comparison with prior methods (reviewer risk 1) | 2024 GINE (two variants), LR/RF on sets v1 and v5, BitcoinHeist features → new rows in Table 10 |
| Headline uses future information (risk 3) | As-of ladder with tip mirrors, exact as-of pass, fresh-address result chosen on validation → §8.6, abstract, conclusion |
| Test-guided development (risk 2) | Out-of-fold validation evidence for every choice, with "not supported by validation" reported → §7, §8.4, §8.7 |
| Single seeds, i.i.d. bootstrap (risk 4) | Seeds 43/44, n = 3 means, cluster bootstrap → Table 11, §10 |
| Generalisation and era (risk 5) | Forward-in-time and leave-one-source-out restrictions, era probe, final-network hold-out (if time) → new §8 subsection, §10 |
| Placement claim confounded | Shuffled-retrain and pooled-summary controls → contribution 7, §9.2, conclusion |
| Reproducibility | Appendix draft from the code; all CHECK items answered with file:line evidence → appendix, §5–§7 |
| Mocks and placeholders | Table 4 counts, Table 13 pending rows, parameter counts, stacker weights, Ransomwhere count → paper edit list |
| Licence and ethics decisions | Counts per source and metrics without Real-CATS/Conti → your decision at the gate |

## What you do next

1. Read §0 of [[Run plan]] (the pre-registered decisions) and change anything you disagree with **now**.
2. On the training machine, copy the files of `run/`, plus `Paper.md`, `TODO.md` and both Review notes, into `validation-model/paper_run/`.
3. Open Claude Code in the repository and paste the first-session prompt from [[Claude Code prompt]]; afterwards use the resume prompt.
4. Answer the author gates when asked (Real-CATS and Conti before Tier 2; data release before the final reports).
5. When the run finishes, copy `reports/` into `projects/bitcoin-paper/results/` and ask in the paper chat to update the paper.
