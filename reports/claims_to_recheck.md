# Claims that depend on numbers: recheck list

Paper text: `reports/paper_snapshot.md` (SHA-256 e24f885d…3b48). Every value below comes from stored files only, recomputed by `report/paper_number_diff.py` and `evaluation/revalidate.py` (dev worktree `vm-dev`, uncommitted). Each value is also a row in `reports/paper_number_diff.csv`.

Verdicts:
- **holds**: the claim is true on the stored numbers.
- **wording**: the numbers are right, but the sentence says something slightly different.
- **fails**: the claim is false on the stored numbers.
- **open**: the claim cannot be checked from stored files, or depends on a new run.

## Results claims (§8, abstract, conclusion)

| # | Anchor | Claim | Numbers it depends on (recomputed) | Verdict |
| --- | --- | --- | --- | --- |
| 1 | Abstract, ^c2, ^x9 | Chain statistics raised ensemble AP by 0.037 over three steps. | S5 − S2 = 0.8617 − 0.8248 = 0.0369 | holds |
| 2 | ^x2 | Each feature set adds to the one before. | Tree AP: v1 0.760, v2 0.806, v3 0.812, v4 0.838, v5 0.842 | holds |
| 3 | ^x2, ^s3 | Tree models come within 0.006 AP of the GNNs. | Best network (SAGE+AE) 0.8477 − tree v5 0.8424 = 0.0053 | holds |
| 4 | ^x2 | The ensemble adds 0.014 AP over its best member. | 0.8617 − 0.8477 = 0.0140 | holds |
| 5 | ^x3 | The two networks and tree v5 trace almost the same PR curve. | AP 0.842 / 0.847 / 0.848 | holds (qualitative) |
| 6 | ^x3 | Networks beat the tree on CryptoWall; the tree leads on giveaway scams ("earlier members"). | S1 members (ensemble_v4.json): CryptoWall 0.524 / 0.294 / 0.028; giveaway 0.329 / 0.267 / 0.403 | wording: say "members of step S1" |
| 7 | ^x4 | At 0.1–5% false alarms, the ensemble's recall is 1.6–3 pp above the best single model. | 1.59–2.97 pp | holds |
| 8 | ^x4 | 3,809 vs 3,648 anomalies at 300 false alarms; AP +0.014 [0.012, 0.016]. | 3,809 / 3,648; +0.0141, iid bootstrap [0.0121, 0.0161] | holds. The cluster interval (Louvain, C16) is still to be added. |
| 9 | ^x5 | The F0.5 threshold sits on a flat part (0.63–0.68, precision 0.912–0.924, AP varied by 0.0003). | e_4_0/1/2: τ 0.631–0.675, precision 0.912–0.924, AP SD 0.0003 | holds |
| 10 | ^x6 | Flag and review together catch 89.1%; the review tier holds 12.0% of whites. | 0.8914; 0.1196 | holds |
| 11 | ^x7 | The ensemble is at least as good as both networks in all twelve families. | 0 of 12 families below max(GINE, SAGE+AE) recall | holds |
| 12 | ^x7, Figure 10 | Gain largest where both networks are weak: +0.07 investment scams and reported ransomware, +0.06 darknet. | Against tree v5 + GINE (the plotted models): +0.067 / +0.066 / +0.058. Against both networks: +0.025 / +0.042 / +0.006 | **wording**: name the comparison models (tree v5 and GINE); Figure 10's caption says SAGE+AE |
| 13 | ^x7 | Cerber, Locky and Deadbolt are detected by every model. | Recall ≥ 0.93 for every model (Locky SAGE+AE 0.931) | holds |
| 14 | ^x8 | Against S4, Locky, CryptXXX, blackmail and sextortion improved; CryptoWall fell; giveaway and impersonation decreased. | Locky 0.917→0.964, CryptXXX 0.776→0.855, blackmail 0.387→0.428, sextortion 0.270→0.313, CryptoWall 0.358→0.152, giveaway 0.523→0.485, impersonation 0.275→0.257 | holds |
| 15 | ^x8, ^l3 | Recall 0.98 / 0.95 for 2016 / 2017 (2,109 anomalies); 0.31–0.61 for every year 2018–2024. | 0.978 / 0.951; 0.312–0.607 (year = floor(year_med)) | holds |
| 16 | ^x9 | The S3 / S4 gains (+0.018 / +0.006) are 10–30× the seed SD. | +0.0178 (seed 42) and +0.0059 (seed means; seed 42 alone +0.0050); SD 0.0006 | holds. Say that +0.006 is the seed-mean step. |
| 17 | ^x10 | Coarsening costs little; no-overlap 0.846→0.860; era-neutral 0.792→0.819. | 0.835; 0.8465→0.8599; 0.7923→0.8188 | holds |
| 18 | ^x10, ^l6 | With year features as a control the gain shrinks from +0.026 to +0.015; +0.008 within 2013–2018; r = 0.38. | +0.0263; +0.0151; +0.0078; 0.376 | holds |
| 19 | ^x10, ^s6 | Hold-out AP improves for 5 of the 6 largest non-Cerber/Locky families; only Deadbolt falls. | 5 of 6; Deadbolt 0.328→0.282 | holds |
| 20 | ^x10 | The activity step (+0.006) comes only from graphs that share a counterparty. | no-overlap 0.859→0.860; overlap 0.832→0.840 (3-seed means) | holds |
| 21 | ^x11 | Each network alone matches the S4 ensemble (0.848). | GINE 0.8472, SAGE+AE 0.8477, S4 0.8476 | holds |
| 22 | ^x11, ^s3, abstract | Node inputs help far more than graph-level degree (+0.007–0.008 vs 0.036–0.041). | Graph-level +0.0076 / +0.0078. Node +0.0415 (GINE) / +0.0353 (SAGE+AE): 0.035–0.042 exact; 0.036–0.041 comes from rounded values | holds; **rounding** in the range |
| 23 | ^x11 | The per-node gain holds on era-neutral (+0.049 / +0.043) and no-overlap (+0.028 / +0.023). | +0.0489 / +0.0430; +0.0281 / +0.0233 | holds |
| 24 | ^x13 | Coarse rounding changes AP by at most 0.002. | max 0.0018 | holds |
| 25 | ^x13, ^s3 | Shuffling costs 0.10 / 0.08 AP, more than the whole per-node gain. | 0.1045 / 0.0801 > 0.0415 / 0.0353 | holds |
| 26 | ^x13 | Count matters most, rate and lifetime about equally, receive share hardly at all. | 0.664 / 0.755 / 0.752 / 0.845 (GINE) | holds |
| 27 | ^x14 | 71% of nodes keep their values; mean log count falls by 0.21. | Not stored. W1 found ~69% on 2 × 2M-row slices. | **open** (CPU pass over node_chain*_v1.npy in a disk slot) |
| 28 | ^x15 | As-of degree keeps about two thirds of the gain (0.017 of 0.026; 55% era-neutral). | 0.0171 / 0.0263 = 65%. The 55% uses the ablation runs (ablation_chain_union.json: 0.7923 / 0.8194 / 0.8073). With members v_8_0 / v_10_0 / v_10_2 it is 62%. | holds, but **Table 13's v4a row mixes runs**: AP 0.829 (both runs) with era-neutral 0.807 (ablation run; member v_10_2 = 0.809) |
| 29 | ^x15 | The tip-trained GINE scored on as-of statistics (0.778) is below the GINE without statistics (0.806). | 0.7780 < 0.8057 | holds |
| 30 | ^x16 | 0.836 is "an upper bound for a strictly no-future setting". | e_6_1 0.8356 | open, logical: the approximation keeps later information, but it can also lose signal (C3), so "upper bound" is not guaranteed. Suggest "approximately as-of". |

## Table 14 and the discussion (§8.7, §9, §10)

| # | Anchor | Claim | Numbers | Verdict |
| --- | --- | --- | --- | --- |
| 31 | Table 14, co-spend | Lower in every category, even ransomware. | Base → co-spend per category: ransomware 0.955→0.927, scam 0.376→0.257, … terrorism 0.0046→0.0052 | **fails** for terrorism (43 graphs, AP ≈ 0.005): say "lower in every category except terrorism, where AP is near zero" |
| 32 | Table 14, reweighting | 6 variants; AP 0.811–0.812 in five, 0.789 with exchange customers dropped. | 7 non-base variants: 0.8121, 0.8105, 0.8120, 0.8119, 0.8116, 0.8086, and 0.7892 (dropped) | **fails** on the count and range: "seven variants; 0.809–0.812 in six" |
| 33 | Table 14, hub counts | 0.812 → 0.84 only when evaluation graphs count; 0.755 from train only. | 0.8396 / 0.8391 (two runs); 0.7555 | holds |
| 34 | Table 14, network family balancing | SAGE+AE −0.007; ensemble with both balanced −0.0015. | Against seed 42: −0.0094 and −0.0018 (e_4_4). Against seed means: −0.0074 and −0.0013. | wording: state that the deltas are against the 3-seed mean |
| 35 | Table 14, strong family balancing (D1) | AP −0.03 to −0.04 for GraphSAGE, SAGE+AE and GAT; "GCN improved"; FA 1.2% → 2.2%. | GraphSAGE −0.028, SAGE+AE −0.034, GAT −0.041, **GCN −0.013**. FA rates not located. | **fails** for GCN on AP: GCN also lost AP. Say what improved for GCN (e.g. macro family AP) or drop it |
| 36 | Table 14, chain degree in GNNs | +0.007–0.008 each; no ensemble gain (0.843 and 0.848 unchanged). | +0.0076 / +0.0078; e_6_3 0.8428 vs e_6_0 0.8426; e_7_6 0.8478 vs e_7_0 0.8476 | holds (exact range 0.008–0.008) |
| 37 | Table 14, other combiners | Test AP 0.8612–0.8620. | Script lost (scratchpad) | **open** (CPU, minutes, from stored member logits) |
| 38 | Table 14, era-balanced training | +0.003 ROC AUC. | No run, script or log found | **open**: author must name the run, or drop the row |
| 39 | Table 14, pilot | "Two larger variants at three times the size" (0.686, 0.707). | hop15 = same graphs + per-node chain context (0.6858); hop2 = second-hop transactions (0.7066) | **wording**: hop15 is not larger. It is an early per-node-context result that did not help, so mention it beside contribution 7. |
| 40 | ^x18 | Co-spend neighbours: 71% below 0.5 (median 0.24), against 11–23% for reported anomalies. | n-weighted 70.1%; per-category medians 0.15–0.27; 11.9–23.4% | holds (70% exact) |
| 41 | ^s2 | GINE, added at D3, scored below SAGE+AE (0.812 vs 0.828). | 0.8122 / 0.8276 | holds |
| 42 | ^s3, ^c2 | Layers within 0.002 ROC AUC and 0.027 AP on D2. | 0.0017; 0.0277 | holds; exact AP spread rounds to 0.028 |
| 43 | ^s4, Table 16 | (S2) Exchanges and Lightning raise no false alarm; random whites cause 256 of 280; 2020–2022 worst (1.0–1.1%); exchange customers are 25% of training graphs. | 0 / 0; 256 / 280; 1.00–1.13% by sampling batch (0.95–1.21% by graph year); 24.9% | holds. Name the batch definition. For e_8_1 (C10): 320 of 332 random, 12 exchange customers. |
| 44 | ^s5 | The review band lifts scam / extortion / reported ransomware / illicit services from 21–29% to 83–86%; theft, terrorism and sanctions stay below 70%; 28.8% of reviewed graphs are anomalies; ~2% at a 1% base rate. | 21–29% → 83–86%; max 68.2%; 28.8%; 2.35% | holds |
| 45 | ^s6 | Families theft, romance, clipper, terrorism and sanctions have 22–86 test graphs. | Theft 86, Romance 65, Clipper 59, Terrorism 24, OFAC 22 | holds |
| 46 | ^l2 | A single GNN varied by 0.002–0.007 AP across seeds; averaging three seeds raised it by 0.005–0.007. | SD 0.0019–0.0065 (max−min ranges 0.004–0.013); 3-seed mean-logit AP − mean single AP = 0.0046–0.0072 (against seed 42 alone 0.0004–0.0045) | holds once the definitions are stated: "SD" and "against the mean single-seed AP" |
| 47 | ^l3 | 73% of the 2,503 misses lie outside the top 4,191 of every member. | 73.4% | holds |
| 48 | ^l5 | 82% of test graphs share a counterparty; 1,113 busier anomalies left AP unchanged (0.812 vs 0.811). | 81.8%; 0.8119 / 0.8112 | holds |
| 49 | ^l5 | Target exposure was not repeated for D4. | graph_meta: 0 of 43,800 test and 0 of 44,482 validation targets occur in a training graph. This follows from the pruning: a test target's transactions are all in its own graph, so they are pruned from training graphs. | **update**: replace the sentence (see check_closure_draft.md) |
| 50 | ^c2 | The two final networks differ by 0.001. | 0.8477 − 0.8472 = 0.0005 | wording: "by 0.0005" |

## Dataset and setup claims

| # | Anchor | Claim | Numbers | Verdict |
| --- | --- | --- | --- | --- |
| 51 | ^d1, ^q2, ^d6, Table 4, Table 9 | 300,424 whites and 51,077 anomalies (14.5%). | 296,424 / 55,077 (15.67%). Train 42,031 (15.97%), validation 6,684 (15.03%), test 6,362 (14.53%) | **fails**: replace the totals; 14.5% is the test share only |
| 52 | ^q4, Table 2 | Anomalies cluster in 2016–2017 (a third of test anomalies). | 2,109 / 6,362 = 33.1% | holds |
| 53 | Table 2, ^q5, Table 9, ^l3 | Cerber and Locky are 31% of test anomalies. | 1,975 / 6,362 = 31.0% | holds |
| 54 | ^d16, ^l5 | 7,963 test graphs (18%) share no counterparty. | 7,963 (18.2%). Validation: 8,168 | holds |
| 55 | ^d15 | 73,271 pruned training graphs; 38 test graphs with identical feature vectors. | 73,271; 38 | holds. Also: 23 of the 38 are anomalies; all share the label (W1 10b). |
| 56 | ^e2 | One run takes 7–9 hours; about 8 minutes per epoch. | 7.6 h / 9.1 h; GINE 11.1 min per epoch, SAGE+AE 8.3 min | **fails** for GINE: say "8–11 minutes per epoch" |
| 57 | ^m10b, ^m11c | "About 180,000 / 220,000 parameters." | 182,789 / 221,222 | replace with the exact values |
| 58 | Table 3, ^d6 | BitcoinHeist 20,849; about 178,000 unique anomaly addresses. | 20,848; 178,325 | replace |
| 59 | ^d5 | BitMEX alone publishes 336,000 addresses. | Tag pack: 335,932 available, 3,000 kept | holds; cite the tag pack |
| 60 | Table 3, ^d4 | Block-sampled whites: 88,904 + 112,541 = 201,445 addresses. | Address counts need the scan white lists (not read). graph_meta: 207,693 block-sampled white graphs (scan 82,596 + top-ups 125,097). | **open** |

Not checkable from stored files (each needs a log or a pass; listed with status `not-recomputable` in the CSV):
- ^d13 pipeline-validation counts;
- ^d6 counts 242,646 / 128,626 / 15,741 / 2,936 / 2,933;
- ^d4 out-of-fold shares 2.4–2.7%;
- ^d10 "40 times smaller";
- ^d14 31,834;
- ^e2 throughput (35%, 3.8, 11–16);
- ^s1 / ^p5 D1 audit shares (84–87%, 90%, 0.30–0.58);
- Table 15 D1 anomaly share 15.1%;
- Table 7 group sizes (the totals are verified from code).
