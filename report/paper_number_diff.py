"""Paper number diff (run plan §8.1-8.2): every number of reports/paper_snapshot.md -> recomputed value, class, status.

Stored files only (scores npz, result.json, ablation JSON, logs, split_report.json, runs/graph_meta.npz,
reports/w1_facts.json); no GPU, no dataset folders. Classes (§8.1): a = recompute from stored predictions;
b = tabular ablation (stored JSON of the original run); c = GPU re-score (stored perturbation JSON);
d = other dataset / split / pilot (stored result.json or logs); e = data counts and configuration facts;
f = literature. Notation (list numbers, licence versions, section numbers, formula indices) is dropped and
counted separately.

usage (working directory = main repository):
    python /home/sempai/Projects/vm-dev/report/paper_number_diff.py reports/paper_number_diff.csv
"""

import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from evaluation import metrics as M
from evaluation import revalidate as R
from evaluation.families import WHITE, family_report
from paper_numbers_extract import extract


def J(path):
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------------ stored values
V, SRC = {}, {}
RUNS = {
    "tree_v1": "data/models/v4/tabular/v_7_0", "tree_v2": "data/models/v4/tabular/v_7_1",
    "tree_v3": "data/models/v5/tabular/v_8_0", "tree_v3fb": "data/models/v5/tabular/v_8_1",
    "tree_v4": "data/models/v7/tabular/v_10_0", "tree_v4fb": "data/models/v7/tabular/v_10_1",
    "tree_v4a": "data/models/v7/tabular/v_10_2", "tree_v5": "data/models/v7/tabular/v_11_0",
    "tree_v5fb": "data/models/v7/tabular/v_11_1",
    "gine": "data/models/v8/gine/v_12_0", "sage": "data/models/v8/sage_autoencoder/v_12_0",
    "gine_typed": "data/models/v5/gine/v_8_0", "sage_typed": "data/models/v5/sage_autoencoder/v_8_0",
    "gine_f4": "data/models/v7/gine/v_10_0", "sage_f4": "data/models/v7/sage_autoencoder/v_10_0",
}
ENS = {"e_8_1": "data/models/v8/ensemble/e_8_1", "e_8_0": "data/models/v8/ensemble/e_8_0",
       "e_8_2": "data/models/v8/ensemble/e_8_2", "e_7_0": "data/models/v7/ensemble/e_7_0",
       "e_7_4": "data/models/v7/ensemble/e_7_4", "e_7_5": "data/models/v7/ensemble/e_7_5",
       "e_7_6": "data/models/v7/ensemble/e_7_6", "e_6_0": "data/models/v7/ensemble/e_6_0",
       "e_6_8": "data/models/v7/ensemble/e_6_8", "e_6_9": "data/models/v7/ensemble/e_6_9",
       "e_6_1": "data/models/v7/ensemble/e_6_1", "e_6_3": "data/models/v7/ensemble/e_6_3",
       "e_4_0": "data/models/v5/ensemble/e_4_0", "e_4_1": "data/models/v5/ensemble/e_4_1",
       "e_4_2": "data/models/v5/ensemble/e_4_2", "e_4_3": "data/models/v5/ensemble/e_4_3",
       "e_4_4": "data/models/v5/ensemble/e_4_4", "e_4_5": "data/models/v5/ensemble/e_4_5",
       "e_4_6": "data/models/v5/ensemble/e_4_6", "e_4_7": "data/models/v5/ensemble/e_4_7",
       "e_3_0": "data/models/v4/ensemble/e_3_0", "e_3_1": "data/models/v4/ensemble/e_3_1",
       "e_3_2": "data/models/v4/ensemble/e_3_2", "e_2_0": "data/models/v3/ensemble/e_2_0"}


def put(key, value, src):
    V[key], SRC[key] = value, src


def load_values():
    # single models: raw scores (C19), gate-mode years / no-overlap
    test_ref = R.load_scores(f"{RUNS['gine']}/scores_test.npz")
    test = R.split_data("test", test_ref["names"], test_ref["labels"])
    y = test.y
    e81 = J(f"{ENS['e_8_1']}/result.json")
    member_of = {"tree_v1": "tabular", "tree_v3": "tabular_f3", "tree_v4": "tabular_f4", "tree_v5": "tabular_f5",
                 "gine": "gine_nc", "sage": "sage_autoencoder_nc"}
    for key, run in RUNS.items():
        data = R.load_scores(f"{run}/scores_test.npz")
        assert data["names"] == test.names
        s = data["scores"]
        put(f"{key}.ap", M.ap(y, s), run)
        put(f"{key}.auc", M.roc_auc(y, s), run)
        put(f"{key}.tm_ap", M.era_neutral(y, s, test.era_bins)["average_precision"], run)
        put(f"{key}.noov_ap", M.ap(y[test.no_overlap], s[test.no_overlap]), run)
        V[f"{key}.scores"] = s
        if key in member_of:
            at = e81["members"][member_of[key]]["test"]["at_threshold"]
            put(f"{key}.precision", at["precision"], f"{ENS['e_8_1']}/result.json")
            put(f"{key}.recall", at["recall"], f"{ENS['e_8_1']}/result.json")
    for key in ("tree_v3", "tree_v3fb"):
        r = J(f"{RUNS[key]}/result.json")
        put(f"{key}.macro", r["test_families"]["macro_ap"], RUNS[key])
        put(f"{key}.far", r["test_families"]["false_alarm_rate"], RUNS[key])
    # ensembles (stored result.json; the gate reproduces them bit-exactly from member scores)
    for key, run in ENS.items():
        r = J(f"{run}/result.json")
        t = r["stacked"]["test"]
        put(f"{key}.ap", t["average_precision"], run)
        put(f"{key}.auc", t["roc_auc"], run)
        put(f"{key}.tm_ap", t.get("time_matched", {}).get("average_precision"), run)
        put(f"{key}.precision", t["at_threshold"]["precision"], run)
        put(f"{key}.recall", t["at_threshold"]["recall"], run)
        put(f"{key}.tp", t["at_threshold"]["true_positives"], run)
        put(f"{key}.fp", t["at_threshold"]["false_positives"], run)
        put(f"{key}.threshold", r["threshold"], run)
        if "test_families" in r:
            put(f"{key}.wodom", r["test_families"]["ap_without_dominant"], run)
            put(f"{key}.macro", r["test_families"]["macro_ap"], run)
            put(f"{key}.far", r["test_families"]["false_alarm_rate"], run)
        if Path(f"{run}/scores_test.npz").exists() and key in ("e_8_1", "e_7_0", "e_4_0", "e_6_1"):
            z = np.load(f"{run}/scores_test.npz", allow_pickle=False)
            order = {n: i for i, n in enumerate(test.names)}
            s = np.empty(len(y))
            s[[order[n] for n in z["names"].tolist()]] = z["scores"]
            V[f"{key}.scores"] = s
            put(f"{key}.noov_ap", M.ap(y[test.no_overlap], s[test.no_overlap]), run)
    for name, ids in {"S1": ("e_3_0", "e_3_1", "e_3_2"), "S2": ("e_4_0", "e_4_6", "e_4_7"),
                      "S3": ("e_6_0", "e_6_8", "e_6_9"), "S4": ("e_7_0", "e_7_4", "e_7_5"),
                      "S2net": ("e_4_0", "e_4_1", "e_4_2")}.items():
        aps = np.array([V[f"{i}.ap"] for i in ids])
        put(f"{name}.mean", float(aps.mean()), ", ".join(ENS[i] for i in ids))
        put(f"{name}.sd", float(aps.std(ddof=1)), ", ".join(ENS[i] for i in ids))
        put(f"{name}.range", float(aps.max() - aps.min()), ", ".join(ENS[i] for i in ids))
    thr = [V[f"{i}.threshold"] for i in ("e_4_0", "e_4_1", "e_4_2")]
    prec = [V[f"{i}.precision"] for i in ("e_4_0", "e_4_1", "e_4_2")]
    put("S2net.thr_min", min(thr), ENS["e_4_0"]), put("S2net.thr_max", max(thr), ENS["e_4_0"])
    put("S2net.prec_min", min(prec), ENS["e_4_0"]), put("S2net.prec_max", max(prec), ENS["e_4_0"])
    # tree seeds
    for key, runs in {"v3": ("data/models/v5/tabular/v_8_0", "data/models/v5/tabular/v_8_0_s43", "data/models/v5/tabular/v_8_0_s44"),
                      "v4": ("data/models/v7/tabular/v_10_0", "data/models/v7/tabular/v_10_0_s43", "data/models/v7/tabular/v_10_0_s44"),
                      "v5": ("data/models/v7/tabular/v_11_0", "data/models/v7/tabular/v_11_0_s43", "data/models/v7/tabular/v_11_0_s44")}.items():
        aps = np.array([M.ap(y, R.load_scores(f"{r}/scores_test.npz")["scores"]) for r in runs])
        put(f"treeseed_{key}.mean", float(aps.mean()), ", ".join(runs))
        put(f"treeseed_{key}.sd", float(aps.std(ddof=1)), ", ".join(runs))
    # GNN seed spread and 3-seed logit averaging (earlier networks: f3 v_8_0, f2 v_7_1)
    spreads, gains = [], []
    for base in ("data/models/v5/gine/v_8_0", "data/models/v5/sage_autoencoder/v_8_0", "data/models/v4/gine/v_7_1",
                 "data/models/v4/sage_autoencoder/v_7_1"):
        runs = [base, base + "_s43", base + "_s44"]
        if not all(Path(f"{r}/scores_test.npz").exists() for r in runs):
            continue
        ss = [R.load_scores(f"{r}/scores_test.npz")["scores"] for r in runs]
        aps = [M.ap(y, s) for s in ss]
        spreads.append(float(np.std(aps, ddof=1)))
        gains.append(M.ap(y, np.mean([R.logit(s) for s in ss], axis=0)) - float(np.mean(aps)))
    put("gnnseed.sd_min", min(spreads), "data/models/v5/{gine,sage_autoencoder}/v_8_0*, data/models/v4/*/v_7_1*")
    put("gnnseed.sd_max", max(spreads), "data/models/v5/{gine,sage_autoencoder}/v_8_0*, data/models/v4/*/v_7_1*")
    put("gnnseed.avggain_min", min(gains), "data/models/v5/*/v_8_0*, data/models/v4/*/v_7_1*")
    put("gnnseed.avggain_max", max(gains), "data/models/v5/*/v_8_0*, data/models/v4/*/v_7_1*")
    # e_8_1 harness metrics (gate mode)
    s81 = V["e_8_1.scores"]
    thr81 = V["e_8_1.threshold"]
    put("e_8_1.at300", M.anomalies_at_false_alarms(y, s81, 300), ENS["e_8_1"])
    put("e_7_0.at300", M.anomalies_at_false_alarms(y, V["e_7_0.scores"], 300), ENS["e_7_0"])
    rates = M.recall_at_false_alarm_rates(y, s81)
    best = np.max([[v for v in M.recall_at_false_alarm_rates(y, V[f"{k}.scores"]).values()]
                   for k in ("gine", "sage", "tree_v5")], axis=0)
    gap = np.array(list(rates.values())) - best
    sel = [i for i, r in enumerate(M.FALSE_ALARM_RATES) if 0.001 <= r <= 0.05]
    put("fig7.gap_min_pp", 100 * gap[sel].min(), ENS["e_8_1"]), put("fig7.gap_max_pp", 100 * gap[sel].max(), ENS["e_8_1"])
    band = J(f"{ENS['e_8_1']}/result.json")["review_band"]["test"]
    put("e_8_1.review_graphs", band["tiers"]["review"]["graphs"], ENS["e_8_1"])
    put("e_8_1.review_anom", band["tiers"]["review"]["anomalies"], ENS["e_8_1"])
    put("e_8_1.review_whites", band["tiers"]["review"]["whites"], ENS["e_8_1"])
    put("e_8_1.review_white_share", band["tiers"]["review"]["share_of_whites"], ENS["e_8_1"])
    put("e_8_1.review_anom_share", band["tiers"]["review"]["anomaly_share"], ENS["e_8_1"])
    put("e_8_1.flag_review_recall", band["recall_flag_or_review"], ENS["e_8_1"])
    put("e_8_1.prec_base1", M.precision_at_base_rate(V["e_8_1.recall"], V["e_8_1.far"])["0.01"], ENS["e_8_1"])
    review_prec = M.precision_at_base_rate(band["tiers"]["review"]["anomalies"] / y.sum(),
                                           band["tiers"]["review"]["whites"] / (y == 0).sum())["0.01"]
    put("e_8_1.review_prec_base1", review_prec, ENS["e_8_1"])
    put("e_8_1.flagged", V["e_8_1.tp"] + V["e_8_1.fp"], ENS["e_8_1"])
    put("e_8_1.misses", int(y.sum()) - V["e_8_1.tp"], ENS["e_8_1"])
    put("random_ap_24", 24 / (24 + int((y == 0).sum())), "arithmetic")
    years = np.floor(test.year_med)
    flag = s81 >= thr81
    by_year = {int(yr): float(flag[(y == 1) & (years == yr)].mean()) for yr in range(2013, 2025) if ((y == 1) & (years == yr)).any()}
    put("year.2016", by_year[2016], ENS["e_8_1"]), put("year.2017", by_year[2017], ENS["e_8_1"])
    late = [by_year[yr] for yr in range(2018, 2025)]
    put("year.late_min", min(late), ENS["e_8_1"]), put("year.late_max", max(late), ENS["e_8_1"])
    put("year.n1617", int(((y == 1) & ((years == 2016) | (years == 2017))).sum()), ENS["e_8_1"])
    put("share1617", V["year.n1617"] / int(y.sum()), "test labels + test_year_med.npy")
    fams = test.families
    put("cerber_locky_share", float(np.isin(fams[y == 1], ["Cerber", "Locky"]).mean()), "test labels")
    # misses outside the top-4191 of every member
    k = V["e_8_1.flagged"]
    intop = np.zeros(len(y), bool)
    for key in ("gine", "sage", "tree_v1", "tree_v3", "tree_v3fb", "tree_v4", "tree_v4fb", "tree_v5", "tree_v5fb"):
        s = V[f"{key}.scores"]
        intop |= s >= np.sort(s)[-k]
    miss = (y == 1) & ~flag
    put("misses_outside_tops", float((miss & ~intop).sum() / miss.sum()), ENS["e_8_1"])
    # per-family APs and recalls
    r70 = family_report(test.raw, V["e_7_0.scores"], 0.5)["per_family"]
    put("cryptowall.e70", r70["CryptoWall"]["ap_vs_white"], ENS["e_7_0"])
    put("cryptowall.e81", e81["test_families"]["per_family"]["CryptoWall"]["ap_vs_white"], ENS["e_8_1"])
    put("cryptowall.n", e81["test_families"]["per_family"]["CryptoWall"]["n"], ENS["e_8_1"])
    th = {"gine": e81["members"]["gine_nc"]["test"]["at_threshold"]["threshold"],
          "sage": e81["members"]["sage_autoencoder_nc"]["test"]["at_threshold"]["threshold"],
          "tree_v5": e81["members"]["tabular_f5"]["test"]["at_threshold"]["threshold"]}
    top12 = [f for f, _ in Counter(fams[y == 1]).most_common(12)]
    worse, gain_nets, gain_fig = 0, {}, {}
    for f in top12:
        m = fams == f
        rec = {k: float((V[f"{k}.scores"][m] >= t).mean()) for k, t in th.items()}
        re = float(flag[m].mean())
        worse += re < max(rec["gine"], rec["sage"]) - 1e-12
        gain_nets[f] = re - max(rec["gine"], rec["sage"])
        gain_fig[f] = re - max(rec["gine"], rec["tree_v5"])
    put("fig10.worse_than_nets", worse, ENS["e_8_1"])
    put("fig10.n12", int(np.isin(fams, top12).sum()), ENS["e_8_1"])
    for f, label in (("InvestmentScam", "invest"), ("Ransomware", "rr"), ("DarknetMarket", "darknet")):
        put(f"fig10.gain_nets.{label}", gain_nets[f], ENS["e_8_1"])
        put(f"fig10.gain_fig.{label}", gain_fig[f], "report/paper_notes_data.py figure models (tree v5, GINE)")
    # S1 members (^x3)
    for key, run in {"s1_sage": "data/models/v4/sage_autoencoder/v_7_1", "s1_gine": "data/models/v4/gine/v_7_1",
                     "s1_tree": "data/models/v4/tabular/v_7_1"}.items():
        rep = family_report(test.raw, R.load_scores(f"{run}/scores_test.npz")["scores"], 0.5)["per_family"]
        put(f"{key}.cryptowall", rep["CryptoWall"]["ap_vs_white"], run)
        put(f"{key}.giveaway", rep["GiveawayScam"]["ap_vs_white"], run)
    # perturbation JSONs (Table 12, Table 13 as-of rows)
    for net, run in (("gine", RUNS["gine"]), ("sage", RUNS["sage"])):
        p = J(f"{run}/perturb_node_chain.json")
        for variant, row in p.items():
            for metric in ("ap", "auc", "ap_no_overlap"):
                put(f"perturb.{net}.{variant}.{metric}", row[metric], f"{run}/perturb_node_chain.json")
    # v7 / v6 ablation JSONs
    vd = J("data/models/v7/validate_degree_model.json")
    put("x10.coarse", vd["variants"]["coarse"]["ap"], "data/models/v7/validate_degree_model.json")
    put("x10.noov_base", vd["no_overlap"]["base"]["ap"], "data/models/v7/validate_degree_model.json")
    put("x10.noov_degree", vd["no_overlap"]["degree"]["ap"], "data/models/v7/validate_degree_model.json")
    put("x10.blackmail_base", vd["holdout"]["BlackmailScam"]["base_ap_vs_white"], "data/models/v7/validate_degree_model.json")
    put("x10.blackmail_degree", vd["holdout"]["BlackmailScam"]["degree_ap_vs_white"], "data/models/v7/validate_degree_model.json")
    better = sum(v["degree_ap_vs_white"] > v["base_ap_vs_white"] for v in vd["holdout"].values())
    put("x10.holdout_better", better, "data/models/v7/validate_degree_model.json")
    tc = J("data/models/v7/time_control_chain_degree.json")
    put("x10.year_gain", tc["variants"]["degree_time"]["test_ap"] - tc["variants"]["base_time"]["test_ap"],
        "data/models/v7/time_control_chain_degree.json")
    put("x10.era_gain", tc["in_era"]["degree"]["ap"] - tc["in_era"]["base"]["ap"], "data/models/v7/time_control_chain_degree.json")
    put("x10.corr", tc["corr_with_year_by_class"]["cd_sender_mean_logd"]["0"], "data/models/v7/time_control_chain_degree.json")
    put("q4.year_features", tc["variants"]["base_time"]["test_ap"], "data/models/v7/time_control_chain_degree.json")
    va = J("data/models/v7/validate_degree_model_asof.json")
    put("x15.asof_seed_mean", va["seeds"]["degree"]["ap_mean"], "data/models/v7/validate_degree_model_asof.json")
    put("x15.asof_seed_sd", va["seeds"]["degree"]["ap_std"], "data/models/v7/validate_degree_model_asof.json")
    put("x15.noov_asof", va["no_overlap"]["degree"]["ap"], "data/models/v7/validate_degree_model_asof.json")
    put("x15.coarse", va["variants"]["coarse"]["ap"], "data/models/v7/validate_degree_model_asof.json")
    vact = J("data/models/v7/validate_degree_model_activity.json")
    put("x10.activity_noov_base", vact["no_overlap"]["base"]["ap"], "data/models/v7/validate_degree_model_activity.json")
    put("x10.activity_noov", vact["no_overlap"]["degree"]["ap"], "data/models/v7/validate_degree_model_activity.json")
    ab = J("data/models/v6/ablation_tabular.json")["variants"]
    put("cospend.ap", ab["base+cospend"]["test_ap"], "data/models/v6/ablation_tabular.json")
    put("cospend.ap_w03", ab["base+cospend_w0.3"]["test_ap"], "data/models/v6/ablation_tabular.json")
    put("capped.ap", ab["base+capped"]["test_ap"], "data/models/v6/ablation_tabular.json")
    put("base_v3.ap_v6", ab["base"]["test_ap"], "data/models/v6/ablation_tabular.json")
    sc = J("data/models/v6/ablation_tabular.json")["v5_scores_of_train_graphs"]
    cs = {k: v for k, v in sc.items() if k.startswith("cospend/")}
    put("cospend.below05", sum(v["n"] * v["share_below_0.5"] for v in cs.values()) / sum(v["n"] for v in cs.values()),
        "data/models/v6/ablation_tabular.json")
    base_shares = [sc[k.replace("cospend/", "base/")]["share_below_0.5"] for k in cs]
    put("cospend.base_below_min", min(base_shares), "data/models/v6/ablation_tabular.json")
    put("cospend.base_below_max", max(base_shares), "data/models/v6/ablation_tabular.json")
    medians = [v["median_v5_score"] for v in cs.values()]
    put("cospend.median_min", min(medians), "data/models/v6/ablation_tabular.json")
    put("cospend.median_max", max(medians), "data/models/v6/ablation_tabular.json")
    ww = J("data/models/v7/ablation_white_weights.json")["variants"]
    others = {k: v["test_ap"] for k, v in ww.items() if k != "base"}
    put("reweight.variants", len(others), "data/models/v7/ablation_white_weights.json")
    near = [v for k, v in others.items() if k != "excust_x0"]
    put("reweight.min", min(near), "data/models/v7/ablation_white_weights.json")
    put("reweight.max", max(near), "data/models/v7/ablation_white_weights.json")
    put("reweight.drop_excust", ww["excust_x0"]["test_ap"], "data/models/v7/ablation_white_weights.json")
    put("reweight.fa_random_2020_2022_v3", ww["base"]["fa_random_2020_2022"], "data/models/v7/ablation_white_weights.json")
    ac = J("data/models/v7/ablation_counterparty.json")
    put("hub.ap_counterparty", ac["variants"]["hub"]["test_ap"], "data/models/v7/ablation_counterparty.json")
    put("exposure.gain", ac["variants"]["exposure"]["test_ap"] - ac["variants"]["base"]["test_ap"],
        "data/models/v7/ablation_counterparty.json")
    put("exposure.known", ac["known_outside_split"], "data/models/v7/ablation_counterparty.json")
    hl = J("data/models/v7/hub_leak_check.json")
    put("hub.ap_leak", hl["all"]["test_ap"], "data/models/v7/hub_leak_check.json")
    put("hub.ap_train", hl["train"]["test_ap"], "data/models/v7/hub_leak_check.json")
    put("sage_fb.delta", M.ap(y, R.load_scores("data/models/v5/sage_autoencoder/v_8_2/scores_test.npz")["scores"])
        - V["sage_typed.ap"], "data/models/v5/sage_autoencoder/v_8_2")
    put("ens_fb.delta", V["e_4_4.ap"] - V["e_4_0.ap"], ENS["e_4_4"])
    put("ens_fb.delta_43", V["e_4_3.ap"] - V["e_4_0.ap"], ENS["e_4_3"])
    put("gnn_degree.gine", V["gine_f4.ap"] - V["gine_typed.ap"], RUNS["gine_f4"])
    put("gnn_degree.sage", V["sage_f4.ap"] - V["sage_typed.ap"], RUNS["sage_f4"])
    # class d (stored test.jsonl / result.json of other datasets)
    def last_metrics(run):
        rows = [json.loads(line) for line in open(f"{run}/test.jsonl") if line.strip()]
        return [r.get("metrics", r) for r in rows]
    d1 = {k: last_metrics(f"data/models/{k}/v_4_0")[-1]["average_precision"] for k in ("sage", "gat", "gcn", "sage_autoencoder")}
    d1fb = {k: last_metrics(f"data/models/{k}/v_4_0_fb")[-1]["average_precision"] for k in d1}
    put("d1.best_net", max(d1.values()), "data/models/sage/v_4_0")
    put("d1.tree_min", J("data/models/tabular/v_4_0/result.json")["test_families"]["ap"], "data/models/tabular/v_4_0")
    put("d1.tree_max", J("data/models/tabular/v_4_0_fb/result.json")["test_families"]["ap"], "data/models/tabular/v_4_0_fb")
    for k in d1:
        put(f"d1.fb_delta.{k}", d1fb[k] - d1[k], f"data/models/{k}/v_4_0_fb")
    gat = last_metrics("data/models/gat/v_4_0")
    put("d1.gat_auc", gat[0]["roc_auc"] if "roc_auc" in gat[0] else math.nan, "data/models/gat/v_4_0")
    put("d1.gat_prec_default", gat[0]["anomaly_precision"], "data/models/gat/v_4_0")
    put("d1.gat_prec_tuned", gat[-1]["anomaly_precision"], "data/models/gat/v_4_0")
    for g in ("Cerber", "Locky", "CryptoWall-CryptoLocker-CryptXXX"):
        h = J(f"data/models/sage/v_4_0_fb_holdout_{g}/holdout.json")["held_out"]
        put(f"d1.holdout.{g}.recall", h["recall"], f"data/models/sage/v_4_0_fb_holdout_{g}")
        put(f"d1.holdout.{g}.ap", h["ap"], f"data/models/sage/v_4_0_fb_holdout_{g}")
        put(f"d1.holdout.{g}.base", h["base_rate"], f"data/models/sage/v_4_0_fb_holdout_{g}")
    d2 = {k: last_metrics(f"data/models/v2/{k}/v_5_0")[-1] for k in ("gat", "gcn", "sage", "sage_autoencoder")}
    put("d2.auc_min", min(m["roc_auc"] for m in d2.values()), "data/models/v2/*/v_5_0")
    put("d2.auc_max", max(m["roc_auc"] for m in d2.values()), "data/models/v2/*/v_5_0")
    put("d2.ap_min", min(m["average_precision"] for m in d2.values()), "data/models/v2/*/v_5_0")
    put("d2.ap_max", max(m["average_precision"] for m in d2.values()), "data/models/v2/*/v_5_0")
    put("d2.tree", J("data/models/v2/tabular/v_5_0/result.json")["test_families"]["ap"], "data/models/v2/tabular/v_5_0")
    put("d2.all_min", min(V["d2.ap_min"], V["d2.tree"]), "data/models/v2")
    put("d2.all_max", max(V["d2.ap_max"], V["d2.tree"]), "data/models/v2")
    put("d3.tree", J("data/models/v3/tabular/v_6_0/result.json")["test_families"]["ap"], "data/models/v3/tabular/v_6_0")
    put("d3.ens", V["e_2_0.ap"], ENS["e_2_0"])
    put("d3.gine", last_metrics("data/models/v3/gine/v_6_1")[-1]["average_precision"], "data/models/v3/gine/v_6_1")
    put("d3.sage", last_metrics("data/models/v3/sage_autoencoder/v_6_1")[-1]["average_precision"],
        "data/models/v3/sage_autoencoder/v_6_1")
    for hop in ("hop1", "hop15", "hop2"):
        put(f"pilot.{hop}", last_metrics(f"data/models/pilot/sage_autoencoder/pilot_{hop}")[-1]["average_precision"],
            f"data/models/pilot/sage_autoencoder/pilot_{hop}")
    ex = np.load("data/models/audit/test_exposure_flags.npz")
    put("d3.exposed_share", float(ex["exposed"].mean()), "data/models/audit/test_exposure_flags.npz")
    eb = J("data/models/audit/exposure_breakdown.json")["stacked e_2_0"]
    put("d3.auc_exposed", eb["exposed"]["roc_auc"], "data/models/audit/exposure_breakdown.json")
    put("d3.auc_unexposed", eb["unexposed"]["roc_auc"], "data/models/audit/exposure_breakdown.json")
    for name, path in (("d2", "data/models/audit/split_v2_audit.json"), ("d3", "data/models/audit/split_v3_audit.json")):
        sp = J(path)["splits"]
        for part in ("train", "valid", "test"):
            put(f"{name}.{part}", sp[part]["graphs"], path)
        put(f"{name}.test_share", sp["test"]["anomaly_share"], path)
    # class e: split report, graph_meta, label tables
    rep = J("data/assets/v2/split_v4/split_report.json")
    for part in ("train", "valid", "test"):
        fam = rep["splits"][part]["families"]
        put(f"split.{part}.graphs", rep["splits"][part]["graphs"], "split_v4/split_report.json")
        put(f"split.{part}.anom", sum(n for k, n in fam.items() if k != WHITE), "split_v4/split_report.json")
        put(f"split.{part}.share", V[f"split.{part}.anom"] / V[f"split.{part}.graphs"], "split_v4/split_report.json")
    put("split.total.graphs", sum(V[f"split.{p}.graphs"] for p in ("train", "valid", "test")), "split_v4/split_report.json")
    put("split.total.anom", sum(V[f"split.{p}.anom"] for p in ("train", "valid", "test")), "split_v4/split_report.json")
    put("split.total.white", V["split.total.graphs"] - V["split.total.anom"], "split_v4/split_report.json")
    put("split.total.share", V["split.total.anom"] / V["split.total.graphs"], "split_v4/split_report.json")
    put("split.pruned", rep["pruned"]["graphs"], "split_v4/split_report.json")
    put("test.whites", int((y == 0).sum()), "split_v4 test labels")
    put("test.noov", int(test.no_overlap.sum()), "data/models/v7/test_shared_with_train.npz")
    put("test.noov_share", test.no_overlap.mean(), "data/models/v7/test_shared_with_train.npz")
    put("test.overlap_share", 1 - test.no_overlap.mean(), "data/models/v7/test_shared_with_train.npz")
    au = J("data/models/audit/split_v4_audit_noaddr.json")["checks"]["identical_features"]["test"]["graphs"]
    put("audit.identical", au, "data/models/audit/split_v4_audit_noaddr.json")
    cats = Counter(test.categories[y == 1])
    put("cat.theft", cats["theft"], "test labels"), put("cat.terrorism", cats["terrorism"], "test labels")
    put("cat.sanctions", cats["sanctions"], "test labels")
    meta = np.load("runs/graph_meta.npz", allow_pickle=False)
    tr = meta["split"] == "train"
    put("train.excust_share", float((meta["white_kind"][tr] == "exchange_customer").mean()), "runs/graph_meta.npz")
    hw = J("data/external/hard_whites_v3.json")
    put("hard_whites.labels", len(hw["labels"]), "data/external/hard_whites_v3.json")
    put("hard_whites.bitmex", hw["capped"]["exchange:bitmex"]["available"], "data/external/hard_whites_v3.json")
    put("hard_whites.cap", hw["capped"]["exchange:bitmex"]["kept"], "data/external/hard_whites_v3.json")
    # e_4_0 white kinds by year (Table 16, ^s4) from graph_meta
    ids = {g: i for i, g in enumerate(meta["graph_id"].tolist())}
    idx = np.array([ids[n] for n in test.names])
    kind = meta["white_kind"][idx]
    yr = meta["year"][idx]
    s40 = V["e_4_0.scores"]
    f40 = s40 >= V["e_4_0.threshold"]
    rnd = (y == 0) & (kind == "block_sampled")
    rates = {int(v): float(f40[rnd & (yr == v)].mean()) for v in (2020, 2021, 2022) if (rnd & (yr == v)).any()}
    put("s4.random_2020_2022_min", min(rates.values()), "runs/graph_meta.npz + " + ENS["e_4_0"])
    put("s4.random_2020_2022_max", max(rates.values()), "runs/graph_meta.npz + " + ENS["e_4_0"])
    put("s4.random_fa", int(f40[rnd].sum()), ENS["e_4_0"]), put("s4.total_fa", int(f40[y == 0].sum()), ENS["e_4_0"])
    put("s4.random_n", int(rnd.sum()), "runs/graph_meta.npz")
    for kname in ("exchange_customer", "exchange", "lightning", "miner"):
        m = (y == 0) & (kind == kname)
        put(f"t16.{kname}.n", int(m.sum()), "runs/graph_meta.npz"), put(f"t16.{kname}.fa", int(f40[m].sum()), ENS["e_4_0"])
        put(f"t16.{kname}.far", float(f40[m].mean()), ENS["e_4_0"])
    other = (y == 0) & np.isin(kind, ["gambling", "service", "donation", "wallet_service"])
    put("t16.other.n", int(other.sum()), "runs/graph_meta.npz"), put("t16.other.fa", int(f40[other].sum()), ENS["e_4_0"])
    put("t16.other.far", float(f40[other].mean()), ENS["e_4_0"])
    put("t16.random.far", float(f40[rnd].mean()), ENS["e_4_0"])
    # S2 review band by category (^s5)
    rb = J(f"{ENS['e_4_5']}/result.json")["review_band"]["test"]["by_category"]
    weak = ("scam", "extortion", "ransomware_reported", "illicit_service")
    put("s5.flag_min", min(rb[c]["recall_flag"] for c in weak), ENS["e_4_5"])
    put("s5.flag_max", max(rb[c]["recall_flag"] for c in weak), ENS["e_4_5"])
    put("s5.both_min", min(rb[c]["recall_flag_or_review"] for c in weak), ENS["e_4_5"])
    put("s5.both_max", max(rb[c]["recall_flag_or_review"] for c in weak), ENS["e_4_5"])
    put("s5.small_max", max(rb[c]["recall_flag_or_review"] for c in ("theft", "terrorism", "sanctions")), ENS["e_4_5"])
    # w1 facts
    for f in J("reports/w1_facts.json")["facts"]:
        V[f"w1.{f['id']}"] = f["answer"]
    return test


# ------------------------------------------------------------------ mapping
NOTATION = []  # (anchor, token, reason)
LIT = re.compile(r"^\^(p1|p2|p2b|p4|r\d)$|^Table 1 \| (?!Ours)")


def num(token):
    t = token.replace(",", "").replace("−", "-").replace("%", "").replace("+", "").strip()
    return float(t)


def decimals(token):
    t = token.replace("%", "").strip()
    return len(t.split(".")[1]) if "." in t else 0


def compare(token, value, pct=None, signed_diff=False):
    """same / rounding / changed for a paper token against a recomputed value (fractions for % tokens)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None, None
    pct = token.endswith("%") if pct is None else pct
    shown = value * 100 if pct else value
    d = decimals(token)
    paper = num(token)
    unit = 10 ** -d
    rounded = round(shown + 0.0, d)
    if abs(rounded - paper) < unit / 2:
        return "same", shown
    if d == 0 and not pct and abs(paper) >= 10:  # counts: any difference is a real change
        return "changed", shown
    if abs(shown - paper) <= unit * 1.0 + 1e-12:
        return "rounding", shown
    return "changed", shown


# rule = (anchor, token, occurrence or None) -> dict(cls, key|value, src, note, pct, status)
RULES = {}


def r(anchor, token, cls, key=None, note="", occ=None, value=None, status=None, pct=None, src=None):
    RULES[(anchor, token, occ)] = {"cls": cls, "key": key, "value": value, "note": note, "status": status, "pct": pct,
                                   "src": src}


def rules():
    H = "headline e_8_1 (gate PASS, bit-exact)"
    # abstract and contributions, x1, c1
    for a in ("Abstract (para)", "Contribution 5", "^x1", "^c1"):
        r(a, "351,501", "e", "split.total.graphs"); r(a, "43,800", "e", "split.test.graphs")
        r(a, "0.862", "a", "e_8_1.ap", H); r(a, "0.955", "a", "e_8_1.auc", H)
        r(a, "0.921", "a", "e_8_1.precision", H); r(a, "0.607", "a", "e_8_1.recall", H)
        r(a, "0.89%", "a", "e_8_1.far", H); r(a, "61%", "a", "e_8_1.recall", H)
        r(a, "0.738", "a", "e_8_1.wodom", H); r(a, "4,191", "a", "e_8_1.flagged", H)
        r(a, "0.836", "a", "e_6_1.ap", "as-of result so far = e_6_1; changes when e_8_3..e_8_6 exist (W2)")
        r(a, "0.037", "a", value=V["e_8_1.ap"] - V["e_4_0.ap"], note="S5 - S2 (e_8_1 - e_4_0)",
          src=ENS["e_8_1"] + " - " + ENS["e_4_0"])
    r("Contribution 1", "351,501", "e", "split.total.graphs")
    # §1
    for t in ("0.96", "0.98"):
        r("^p5", t, "d", value=V["d1.best_net"] if t == "0.98" else V["d1.tree_max"],
          note="D1 models 0.96-0.98 (tree 0.956-0.960, networks up to 0.976)", status="verified-from-stored-log",
          src="data/models/{sage,tabular}/v_4_0*")
    r("^p5", "84", "d", note="D1 Cerber+Locky share of test anomalies: D1 audit log not located", status="not-recomputable")
    r("^p5", "87%", "d", note="see 84", status="not-recomputable")
    r("^p5", "0.65", "d", "d2.all_min", "D2 models AP range", status=None)
    r("^p5", "0.68", "d", "d2.all_max", "D2 models AP range")
    r("^p6", "0.81", "f", note="2024 thesis per-class F1 (own earlier work)", status="literature")
    r("^p6", "0.77", "f", note="2024 thesis per-class F1 (own earlier work)", status="literature")
    r("^b7", "1,000", "e", value=1000, note="transaction limit (config max_transactions_per_address)",
      src="models/gnn/*/hyperparams_v8_nc.json")
    r("Table 1 | Ours", "351,501", "e", "split.total.graphs")
    # §4
    r("^q2", "14.5%", "e", "split.total.share", "overall share is 15.67%; 14.5% is the test share")
    r("^q2", "1%", "f", status="literature", note="Chainalysis 2026")
    r("Table 2 | R2", "2016", "e", "share1617", "anomalies cluster in 2016-2017: 33% of test anomalies", status="same")
    r("Table 2 | R2", "2017", "e", "share1617", "see 2016", status="same")
    r("Table 2 | R3", "99,824", "e", "hard_whites.labels", "labelled service whites; 88,731 of them have graphs (W1 9g)")
    r("Table 2 | R4", "1%", "f", status="literature")
    r("Table 2 | R5", "31%", "e", "cerber_locky_share")
    r("^q4", "2016", "e", "share1617", status="same", occ=0); r("^q4", "2017", "e", "share1617", status="same", occ=0)
    r("^q4", "2016", "d", note="D1-era white sampling from 2016-2017 (history; evolution log)", occ=1, status="not-recomputable")
    r("^q4", "2017", "d", note="see above", occ=1, status="not-recomputable")
    r("^q4", "0.812", "a", "tree_v3.ap"); r("^q4", "0.847", "b", "q4.year_features", "v3 + year features control run")
    r("^q5", "31%", "e", "cerber_locky_share")
    for a in ("^q7", "^d2", "^m2"):
        r(a, "975,359", "e", value=975359, note="dataset end block (preflight, STATE.md)", src="runs/STATE.md")
    # §5
    r("^d1", "351,501", "e", "split.total.graphs"); r("^d1", "300,424", "e", "split.total.white")
    r("^d1", "51,077", "e", "split.total.anom"); r("^d1", "14.5%", "e", "split.total.share")
    r("^d3", "2013", "f", status="literature", note="BitcoinHeist coverage"); r("^d3", "2018", "f", status="literature")
    r("Table 3 | BitcoinHeist [@akcora2020]", "20,849", "e", value=20848, note="W1 9b: 20,848 unique anomaly addresses",
      src="reports/w1_facts.json#9b")
    r("Table 3 | BitcoinHeist [@akcora2020]", "2013", "f", status="literature"); r("Table 3 | BitcoinHeist [@akcora2020]", "2018", "f", status="literature")
    r("Table 3 | Ransomwhere [@cable2022]", "11,178", "e", value=11178, src="reports/w1_facts.json#9c")
    r("Table 3 | Ransomwhere [@cable2022]", "4,565", "e", value=4565, src="reports/w1_facts.json#9b")
    r("Table 3 | Real-CATS (Chainabuse reports) [@shi2025", "27,994", "e", value=27994, src="reports/w1_facts.json#9b",
      note="row also names Conti payments, which contribute no address (W1 9e, C25)")
    r("Table 3 | WatchYourBack tag database [@gomez2022wa", "124,918", "e", value=124918, src="reports/w1_facts.json#9b")
    r("Table 3 | Real-CATS benign set, GraphSense, WatchY", "99,824", "e", "hard_whites.labels")
    r("Table 3 | Block-sampled whites, 2013–2024", "201,445", "e", note="sum of the two rounds (88,904 + 112,541) as stated; "
      "graph_meta has 207,693 non-service white graphs (scan 82,596 + top-ups); address counts need the scan white lists", status="not-recomputable")
    r("Table 3 | Block-sampled whites, 2013–2024", "2013", "e", value=None, status="same", note="white batches 2013_2018 .. 2024_v2 in graph_meta")
    r("Table 3 | Block-sampled whites, 2013–2024", "2024", "e", value=None, status="same", note="see 2013")
    r("^d4", "88,904", "e", note="address count of round 1 (scan white lists not read); graph_meta: 82,596 graphs in batch 'scan'", status="not-recomputable")
    r("^d4", "112,541", "e", note="address count of top-up rounds (not read); graph_meta: 125,097 top-up white graphs", status="not-recomputable")
    r("^d4", "2013", "e", status="same", note="white batch names 2013-2024"); r("^d4", "2024", "e", status="same", note="white batch names")
    for t in ("2.4", "2.7%", "2020", "0.8", "1%"):
        r("^d4", t, "b", note="out-of-fold mining on train (data/models/hard_mining/oof_train.py); the log does not hold the shares; "
          "train_oof_tabular_v2.npz could be re-read", status="not-recomputable", src="data/models/hard_mining")
    r("^d5", "3,000", "e", "hard_whites.cap")
    r("^d5", "336,000", "e", "hard_whites.bitmex", "tag-pack size 335,932 (W1 x2); cite the tag pack", status="rounding")
    r("^d6", "242,646", "e", note="topup build log of the last dataset version not re-read", status="not-recomputable")
    r("^d6", "128,626", "e", note="see 242,646", status="not-recomputable")
    r("^d6", "15,741", "e", note="see 242,646", status="not-recomputable")
    r("^d6", "1,000", "e", value=1000, note="config limit")
    r("^d6", "178,000", "e", value=178325, note="'about'; exact 178,325 (W1 9b)", src="reports/w1_facts.json#9b", status="rounding")
    r("^d6", "51,077", "e", "split.total.anom")
    r("^d6", "2,936", "e", note="W1 9c: 2,938 Ransomwhere addresses without transactions (definition differs: 'without a graph')", status="not-recomputable")
    r("^d6", "2,933", "e", note="see 2,936", status="not-recomputable")
    r("^d7", "1,000", "e", value=1000, note="config limit")
    r("^d8", "100", "e", value=100, note="max_tx_fanout 100 (W1 7)", src="models/gnn/*/hyperparams_v8_nc.json")
    r("^d9", "351,501", "e", "split.total.graphs")
    r("^d10", "1", "e", value=1, note="config: 1-1,000 transactions"); r("^d10", "1,000", "e", value=1000, note="config")
    r("^d10", "40", "e", note="GEXF vs cache size ratio: needs a size scan of the HDD folders", status="not-recomputable")
    r("^d11", "2016", "e", "share1617", status="same"); r("^d11", "2017", "e", "share1617", status="same")
    for t in ("15,715", "98", "63", "35", "3", "25", "22"):
        r("^d13", t, "e", note="pipeline validation (pre-split checks, explorer comparisons): logs not in data/models; not re-read",
          status="not-recomputable")
    r("^d14", "31,834", "d", note="first grouped split attempt (earlier dataset); log not located", status="not-recomputable")
    r("^d14", "100", "e", value=100, note="max_group 100 (split_report.json)", src="split_v4/split_report.json")
    for part, label in (("Train", "train"), ("Validation", "valid"), ("Test", "test"), ("Total", "total")):
        a = f"Table 4 | {part}"
        r(a, {"train": "263,219", "valid": "44,482", "test": "43,800", "total": "351,501"}[label], "e", f"split.{label}.graphs")
        r(a, {"train": "38,251", "valid": "6,464", "test": "6,362", "total": "51,077"}[label], "e", f"split.{label}.anom",
          "mock value in the paper" if label in ("train", "valid") else "")
        r(a, "14.5%", "e", f"split.{label}.share")
    r("^d15", "73,271", "e", "split.pruned"); r("^d15", "38", "e", "audit.identical")
    r("^d16", "7,963", "e", "test.noov"); r("^d16", "18%", "e", "test.noov_share")
    r("^d17", "34", "e", "cat.sanctions"); r("^d17", "255", "e", "cat.theft")
    r("Figure 3 caption", "6,362", "e", "split.test.anom"); r("Figure 3 caption", "37,438", "e", "test.whites")
    # §6 configuration facts
    cfg = {"^m1": {"82": 82}, "^m2": {"12": 12, "156,820,326": 156820326}, "^m4": {"8": 8},
           "^m5": {"34": 34, "115": 115, "103": 103}, "^m7": {"12": 12, "8": 8, "82": 82}, "^m8a": {"128": 128},
           "^m10": {"128": 128}, "^m11": {"16": 16}, "^m11b": {"128": 128, "16": 16}, "^m11c": {"16": 16},
           "^m9c": {"16": 16}, "^m9d": {"0.1": 0.1}}
    for a, items in cfg.items():
        for t, v in items.items():
            r(a, t, "e", value=v, note="configuration / feature definition (W1 2a-2d, 12h; hyperparams_v8_nc.json)",
              src="reports/w1_facts.json")
    r("^m9c", "2024", "e", value=None, status="same", note="2024 thesis model (C6)")
    r("^m10b", "180,000", "e", value=182789, note="'about'; exact 182,789 (W1 2a) - replace", src="data/models/v8/gine/train_v_12_0.log",
      status="rounding")
    r("^m11c", "220,000", "e", value=221222, note="'about'; exact 221,222 (W1 2a) - replace", src="data/models/v8/sage_autoencoder/train_v_12_0.log",
      status="rounding")
    from models.tabular.features import feature_columns
    sizes = {v: len(feature_columns(v)) for v in ("v1", "v2", "v3", "v4", "v5")}
    totals = {"v1": {"34": 34}, "v2": {"31": 31, "65": 65}, "v3": {"17": 17, "82": 82}, "v4": {"18": 18, "100": 100},
              "v5": {"15": 15, "115": 115}}
    prev = {"v1": 0, "v2": sizes["v1"], "v3": sizes["v2"], "v4": sizes["v3"], "v5": sizes["v4"]}
    for row in ("v1", "v2", "v3", "v4", "v5"):
        for t in ("34", "5", "10", "3", "2", "1", "31", "65", "6", "7", "8", "17", "82", "4", "18", "100", "1,000", "15", "115"):
            if t in totals[row]:
                is_add = t != str(sizes[row])
                r(f"Table 7 | {row}", t, "e", value=(sizes[row] - prev[row]) if is_add else sizes[row],
                  note="len(feature_columns) in models/tabular/features.py", src="models/tabular/features.py")
            elif row == "v4" and t in ("1,000", "2"):
                r(f"Table 7 | {row}", t, "e", value=num(t), note="service >= 1,000 / one-shot <= 2 transactions (W1 6)",
                  src="data/models/v7/ablation_chain_degree.json")
            else:
                r(f"Table 7 | {row}", t, "e", status="not-recomputable",
                  note="size of a feature group inside the set: editorial grouping of the column list (totals verified); "
                       "check against the appendix list (W1 12h)")
    for a in ("Table 5 | Aggregates, log-scaled", "Table 5 | Type flags", "Table 5 | Chain statistics of an address",
              "Table 5 | Has-statistics flag", "Table 6 | Payment", "Table 6 | Time of day", "Table 6 | Direction"):
        for t in ("5", "2", "4", "1", "3", "6"):
            r(a, t, "e", value=None, status="same", note="node/edge feature counts (W1 2b, graph_cache typed_chain)")
    r("^m6b", "574,326,962", "e", value=574326962, note="v7 counterparty rows (validate_chain_degree)", src="data/models/v7")
    r("^m6b", "266,698", "e", value=266698, note="validate_chain_degree: exact match with scan counts", src="data/models/v7")
    r("^m6b", "351,501", "e", "split.total.graphs")
    r("^m6b", "311.9", "e", value=311.898634, note="validate_node_chain.json nodes", src="data/models/v8/validate_node_chain.json")
    r("^m6b", "296.8", "e", note="nodes with statistics: build_node_chain_features.log (not re-read)", status="verified-from-stored-log",
      src="data/models/v8/build_node_chain_features.log")
    r("^m6b", "13", "e", value=13, note="13 checks in validate_node_chain.json", src="data/models/v8/validate_node_chain.json")
    r("^m6b", "3.06", "e", value=3.05946, note="nodes_checked 3,059,460", src="data/models/v8/validate_node_chain.json")
    m12 = {"2,000": 2000, "10%": 0.10, "8": 8, "4": 4, "0.02": 0.02, "0.1": 0.1, "31": 31, "255": 255, "0": 0, "3": 3,
           "20": 20, "100": 100, "0.5": 0.5, "1.0": 1.0}
    for t, v in m12.items():
        r("^m12", t, "e", value=v, note="tree grid (train_tabular.py GRID/GRID_WIDE; W1 12d)", src="models/tabular/train_tabular.py")
    r("^m13b", "0.812", "a", "tree_v3.ap"); r("^m13b", "0.811", "a", "tree_v3fb.ap")
    r("^m13b", "0.162", "a", "tree_v3.macro"); r("^m13b", "0.170", "a", "tree_v3fb.macro")
    r("^m13b", "0.84%", "a", "tree_v3.far"); r("^m13b", "0.64%", "a", "tree_v3fb.far")
    r("^m14", "9", "e", value=9, note="nine members"); r("^m14", "1", "e", value=1, note="C = 1")
    r("^m15", "5", "e", value=5, note="5-fold OOF (ensemble.py:173)")
    r("^m15", "0.992", "d", "d1.gat_auc"); r("^m15", "0.822", "d", "d1.gat_prec_default")
    r("^m15", "528", "d", note="derived from stored precision 0.822 / recall 0.9717 on D1 test (~529)", status="verified-from-stored-log",
      src="data/models/gat/v_4_0")
    r("^m15", "0.924", "d", "d1.gat_prec_tuned")
    r("^m15", "187", "d", note="derived from stored precision 0.924 / recall 0.906 (~188)", status="verified-from-stored-log",
      src="data/models/gat/v_4_0")
    r("^m15", "0.5", "e", value=0.5, note="beta / default threshold")
    r("^m16", "0.9", "e", value=0.9, note="review_recall 0.9 (config)")
    # §7
    r("^e1", "43,800", "e", "split.test.graphs")
    r("^e2", "12", "e", value=12, note="RTX 4070 12 GB")
    r("^e2", "7", "e", value=7.6, note="range 7-9 h: SAGE+AE 7.6 h, GINE 9.1 h (W1 2e)", status="same",
      src="data/models/v8/sage_autoencoder/history.jsonl")
    r("^e2", "9", "e", value=9.1, note="W1 2e: GINE 9.1 h", src="data/models/v8/gine/history.jsonl")
    r("^e2", "35%", "e", note="iowait measurement (memory/evolution log)", status="not-recomputable")
    r("^e2", "3.8", "e", note="throughput measurement (memory)", status="not-recomputable")
    r("^e2", "11", "e", note="throughput measurement (memory)", status="not-recomputable")
    r("^e2", "16", "e", note="throughput measurement (memory)", status="not-recomputable")
    r("^e2", "8", "e", value=11.1, note="C34: GINE 11.1 min/epoch (46 epochs in 9.1 h); SAGE+AE 8.3 min", src="history.jsonl")
    r("^e2", "2", "e", value=1.97, note="C4: full chain pass 1 h 58 min", src="data/models/v7/chain_degree_20261121_012200.log")
    for t, v in (("128", 128), ("3", 3), ("0.3", 0.3), ("1.0", 1.0), ("0.5", 0.5), ("64", 64), ("150,000", 150000),
                 ("60", 60), ("0.1", 0.1), ("42", 42), ("43", 43), ("44", 44)):
        for a in ("Table 8 | Hidden width, blocks, dropout", "Table 8 | Optimizer", "Table 8 | Learning-rate schedule",
                  "Table 8 | Batch", "Table 8 | Epochs", "Table 8 | Loss", "Table 8 | Seeds"):
            r(a, t, "e", value=v, note="hyperparams_v8_nc.json", src="models/gnn/*/hyperparams_v8_nc.json")
    r("Table 8 | Learning-rate schedule", "3", "e", value=3, note="lr_scheduler patience 3")
    r("Table 8 | Epochs", "10", "e", value=10, note="early_stopping_patience 10")
    r("Table 8 | Optimizer", "-3", "e", value=-3, note="learning rate 1e-3 (exponent)")
    r("Table 8 | Optimizer", "-4", "e", value=-4, note="weight decay 1e-4 (exponent; code default 5e-4 not used)")
    r("Table 8 | Learning-rate schedule", "-5", "e", value=-5, note="min_lr 1e-5 (exponent)")
    r("Table 9 | Average precision (AP)", "14.5%", "e", "split.total.share", "true for test (14.53%); overall 15.67%")
    r("Table 9 | AP without Cerber and Locky", "31%", "e", "cerber_locky_share")
    r("Table 9 | Precision and recall at the threshold", "0.5", "e", value=0.5, note="F0.5")
    r("Table 9 | Per-family and macro family AP", "36", "a", value=36, note="families >= 10 test graphs (gate)")
    r("Table 9 | Per-family and macro family AP", "10", "e", value=10, note="min_family_count")
    r("Table 9 | No-overlap AP", "7,963", "e", "test.noov")
    r("^e4", "1,000", "e", value=1000, note="bootstrap resamples; no stored code (C14); harness reproduces the interval")
    r("^e4", "95%", "e", value=0.95, note="interval level")
    for t in ("42", "43", "44"):
        for a in ("^e4", "^x2b", "Table 10 caption", "Table 11 caption"):
            r(a, t, "e", value=int(t), note="seed ids")
    # §8.1
    r("^x2", "0.052", "a", value=V["tree_v3.ap"] - V["tree_v1.ap"], note="v3 - v1 tree")
    r("^x2", "0.026", "a", value=V["tree_v4.ap"] - V["tree_v3.ap"], note="v4 - v3 tree")
    r("^x2", "0.842", "a", "tree_v5.ap"); r("^x2", "0.847", "a", "gine.ap"); r("^x2", "0.848", "a", "sage.ap")
    r("^x2", "0.006", "a", value=V["sage.ap"] - V["tree_v5.ap"], status="same",
      note="bound 'within 0.006' holds: best network - best tree = 0.0053")
    r("^x2", "0.014", "a", value=V["e_8_1.ap"] - max(V["gine.ap"], V["sage.ap"], V["tree_v5.ap"]), note="ensemble - best member")
    rows10 = {"Tree model, set v1": "tree_v1", "Tree model, set v3": "tree_v3", "Tree model, set v4": "tree_v4",
              "Tree model, set v5": "tree_v5", "GINE": "gine", "SAGE+AE": "sage"}
    for row, key in rows10.items():
        a = f"Table 10 | {row}"
        vals = [V[f"{key}.ap"], V[f"{key}.auc"], V[f"{key}.tm_ap"], V[f"{key}.precision"], V[f"{key}.recall"]]
        RULES[(a, "__columns__", None)] = {"cls": "a", "values": vals, "src": RUNS[key],
                                           "note": "AP/AUC/era-neutral on raw scores (C19); P/R at the member's F0.5 threshold (e_8_1 result.json)"}
    RULES[("Table 10 | Ensemble", "__columns__", None)] = {"cls": "a", "src": ENS["e_8_1"], "note": H,
                                                          "values": [V["e_8_1.ap"], V["e_8_1.auc"], V["e_8_1.tm_ap"],
                                                                     V["e_8_1.precision"], V["e_8_1.recall"]]}
    for t, v in (("34", 34), ("82", 82), ("100", 100), ("115", 115)):
        for row in rows10:
            r(f"Table 10 | {row}", t, "e", value=v, note="feature count")
    r("^x2b", "0.8116", "a", "treeseed_v3.mean"); r("^x2b", "0.0003", "a", "treeseed_v3.sd")
    r("^x2b", "0.8369", "a", "treeseed_v4.mean"); r("^x2b", "0.0011", "a", "treeseed_v4.sd")
    r("^x2b", "0.8429", "a", "treeseed_v5.mean"); r("^x2b", "0.0008", "a", "treeseed_v5.sd")
    r("^x2b", "0.37", "a", value=0.3726, note="e_8_1 weight of plain v5 tree (v_11_0)", src=ENS["e_8_1"])
    r("^x2b", "0.30", "a", value=0.2952, note="GINE weight", src=ENS["e_8_1"])
    r("^x2b", "0.18", "a", value=0.1764, note="SAGE+AE weight", src=ENS["e_8_1"])
    # §8.2
    r("^x3", "0.524", "a", "s1_sage.cryptowall", "members of step S1 (ensemble_v4.json), not 'earlier members' in general")
    r("^x3", "0.294", "a", "s1_gine.cryptowall"); r("^x3", "0.028", "a", "s1_tree.cryptowall")
    r("^x3", "0.403", "a", "s1_tree.giveaway"); r("^x3", "0.329", "a", "s1_sage.giveaway"); r("^x3", "0.267", "a", "s1_gine.giveaway")
    r("^x4", "1.6", "a", "fig7.gap_min_pp", "ensemble - best single model, recall at FAR 0.1%-5%", pct=False)
    r("^x4", "3", "a", "fig7.gap_max_pp", pct=False, status="same", note="max gap 2.97 pp (range 1.59-2.97)")
    r("^x4", "3,809", "a", "e_8_1.at300"); r("^x4", "3,648", "a", "e_7_0.at300"); r("^x4", "300", "e", value=300)
    r("^x4", "0.014", "a", value=V["e_8_1.ap"] - V["e_7_0.ap"], src=ENS["e_8_1"])
    r("^x4", "95%", "e", value=0.95)
    r("^x4", "0.012", "a", value=0.012136, note="harness paired iid bootstrap, 1,000 draws (reports/results_bootstrap.csv); "
      "cluster (Louvain) interval pending", src="reports/results_bootstrap.csv")
    r("^x4", "0.016", "a", value=0.016079, src="reports/results_bootstrap.csv", note="see 0.012")
    r("^x5", "3,859", "a", "e_8_1.tp", H); r("^x5", "6,362", "e", "split.test.anom"); r("^x5", "332", "a", "e_8_1.fp", H)
    r("^x5", "37,438", "e", "test.whites"); r("^x5", "0.5", "e", value=0.5)
    r("^x5", "0.63", "a", "S2net.thr_min"); r("^x5", "0.68", "a", "S2net.thr_max")
    r("^x5", "0.912", "a", "S2net.prec_min"); r("^x5", "0.924", "a", "S2net.prec_max")
    r("^x5", "0.0003", "a", "S2net.sd", "SD of e_4_0/1/2 AP (range 0.0006)")
    r("^x6", "6,290", "a", "e_8_1.review_graphs"); r("^x6", "1,812", "a", "e_8_1.review_anom")
    r("^x6", "89.1%", "a", "e_8_1.flag_review_recall"); r("^x6", "12.0%", "a", "e_8_1.review_white_share")
    r("^x6", "4,478", "a", "e_8_1.review_whites")
    r("^x6b", "14.5%", "e", "split.test.share"); r("^x6b", "0.01", "e", value=0.01)
    r("^x6b", "0.607", "a", "e_8_1.recall"); r("^x6b", "0.0089", "a", "e_8_1.far"); r("^x6b", "0.41", "a", "e_8_1.prec_base1")
    # §8.3
    r("^x7", "+0.07", "a", "fig10.gain_fig.invest",
      "investment scams vs best of tree v5 and GINE (the plotted models); vs both networks the gains are "
      f"{V['fig10.gain_nets.invest']:+.3f} (investment), {V['fig10.gain_nets.rr']:+.3f} (reported ransomware) - text says 'both networks'")
    r("^x7", "+0.06", "a", "fig10.gain_fig.darknet", f"darknet vs tree v5/GINE; vs both networks {V['fig10.gain_nets.darknet']:+.3f}")
    r("^x7", "0.738", "a", "e_8_1.wodom", H); r("^x7", "36", "a", value=36); r("^x7", "0.21", "a", "e_8_1.macro", H)
    r("^x7", "0.0006", "a", "random_ap_24"); r("^x7", "24", "e", value=24, note="example family size")
    r("^x8", "47", "e", "cryptowall.n"); r("^x8", "0.358", "a", "cryptowall.e70"); r("^x8", "0.152", "a", "cryptowall.e81")
    r("^x8", "0.98", "a", "year.2016"); r("^x8", "0.95", "a", "year.2017"); r("^x8", "2,109", "a", "year.n1617")
    r("^x8", "2016", "e", value=None, status="same", note="calendar year = floor(year_med)")
    r("^x8", "2017", "e", value=None, status="same", note="calendar year")
    r("^x8", "0.31", "a", "year.late_min"); r("^x8", "0.61", "a", "year.late_max")
    r("^x8", "2018", "e", value=None, status="same"); r("^x8", "2024", "e", value=None, status="same")
    # §8.4
    r("^x9", "+0.018", "a", value=V["e_6_0.ap"] - V["e_4_0.ap"], note="S3 - S2 (seed 42)")
    r("^x9", "+0.006", "a", value=V["S4.mean"] - V["S3.mean"], note="S4 - S3 seed means (seed 42 alone: "
      f"{V['e_7_0.ap'] - V['e_6_0.ap']:+.4f})")
    r("Table 11 header", "3", "e", value=3, note="three seeds")
    for step, ens, seeds in (("S1", "e_3_0", "S1"), ("S2", "e_4_0", "S2"), ("S3", "e_6_0", "S3"), ("S4", "e_7_0", "S4"),
                             ("S5 (final)", "e_8_1", None)):
        vals = [V[f"{ens}.ap"], V[f"{ens}.auc"]] + ([V[f"{seeds}.mean"], V[f"{seeds}.sd"]] if seeds else [])
        RULES[(f"Table 11 | {step}", "__columns__", None)] = {"cls": "a", "values": vals, "src": ENS[ens],
                                                            "note": "stored ensembles; seed mean ± SD (ddof 1)"}
    r("^x10", "0.838", "a", "tree_v4.ap"); r("^x10", "0.835", "b", "x10.coarse")
    r("^x10", "0.846", "b", "x10.noov_base"); r("^x10", "0.860", "b", "x10.noov_degree")
    r("^x10", "0.792", "a", "tree_v3.tm_ap"); r("^x10", "0.819", "a", "tree_v4.tm_ap")
    r("^x10", "0.38", "b", "x10.corr"); r("^x10", "+0.026", "a", value=V["tree_v4.ap"] - V["tree_v3.ap"])
    r("^x10", "+0.015", "b", "x10.year_gain"); r("^x10", "+0.008", "b", "x10.era_gain")
    r("^x10", "2013", "e", value=None, status="same", note="era window [2013, 2019)"); r("^x10", "2018", "e", value=None, status="same")
    r("^x10", "0.243", "b", "x10.blackmail_base"); r("^x10", "0.303", "b", "x10.blackmail_degree")
    r("^x10", "+0.006", "a", value=V["treeseed_v5.mean"] - V["treeseed_v4.mean"], note="v5 - v4 tree seed means")
    r("^x11", "0.806", "a", "gine_typed.ap"); r("^x11", "0.813", "a", "gine_f4.ap"); r("^x11", "0.847", "a", "gine.ap")
    r("^x11", "0.812", "a", "sage_typed.ap"); r("^x11", "0.820", "a", "sage_f4.ap")
    r("^x11", "0.848", "a", "sage.ap", occ=0); r("^x11", "0.848", "a", "e_7_0.ap", occ=1, note="S4 ensemble")
    r("^x11", "+0.049", "a", value=V["gine.tm_ap"] - V["gine_typed.tm_ap"])
    r("^x11", "+0.043", "a", value=V["sage.tm_ap"] - V["sage_typed.tm_ap"])
    r("^x11", "+0.028", "a", value=V["gine.noov_ap"] - V["gine_typed.noov_ap"])
    r("^x11", "+0.023", "a", value=V["sage.noov_ap"] - V["sage_typed.noov_ap"])
    # Table 12 (class c, stored perturbation JSON)
    t12 = {"Unchanged": "exact", "Rounded: logs to 0.5, share to 0.1": "coarse_half",
           "Rounded: logs to 1.0, share to 0.25": "coarse_one", "Gaussian noise, sd 0.25 on logs, 0.05 on": "jitter",
           "Shuffled among the address nodes of each": "shuffle", "Transaction count replaced by its mean": "mean_logd",
           "Activity rate replaced by its mean": "mean_lograte", "Lifetime replaced by its mean": "mean_loglife",
           "Receive share replaced by its mean": "mean_recv_share", "All removed": "zero"}
    for row, variant in t12.items():
        vals = [V[f"perturb.gine.{variant}.ap"], V[f"perturb.gine.{variant}.auc"], V[f"perturb.gine.{variant}.ap_no_overlap"],
                V[f"perturb.sage.{variant}.ap"]]
        if variant in ("jitter", "mean_lograte", "mean_loglife", "mean_recv_share"):
            vals = vals[:3]
        RULES[(f"Table 12 | {row}", "__columns__", None)] = {
            "cls": "c", "values": vals, "src": f"{RUNS['gine']}/perturb_node_chain.json; {RUNS['sage']}/perturb_node_chain.json",
            "note": "stored perturbation JSON (no per-graph scores: intervals need a GPU re-score, C24)"}
        for t in ("0.5", "0.1", "1.0", "0.25", "0.05"):
            r(f"Table 12 | {row}", t, "e", value=float(t), note="perturbation setting")
    r("^x13", "0.002", "c", value=max(abs(V[f"perturb.{n}.{v}.ap"] - V[f"perturb.{n}.exact.ap"])
                                      for n in ("gine", "sage") for v in ("coarse_half", "coarse_one")), note="max |coarse - exact| AP")
    r("^x13", "0.10", "c", value=V["perturb.gine.exact.ap"] - V["perturb.gine.shuffle.ap"])
    r("^x13", "0.08", "c", value=V["perturb.sage.exact.ap"] - V["perturb.sage.shuffle.ap"])
    r("^x14", "71%", "e", note="as-of table build: W1 5 measured ~69% unchanged on 2 x 2M-row slices; full-table share not stored",
      status="not-recomputable", src="data/models/v8/build_node_chain_asof.py")
    r("^x14", "0.21", "e", note="mean log count drop: not in build_node_chain_asof.log", status="not-recomputable")
    rows13 = {"Tree model, set v3": ("tree_v3", "a"), "Tree model, set v4": ("tree_v4", "a"),
              "Tree model, set v4a": ("tree_v4a", "a"), "Ensemble S2": ("e_4_0", "a"),
              "Ensemble S3 (v4 tree models)": ("e_6_0", "a"), "Ensemble S3 with v4a tree models instead": ("e_6_1", "a"),
              "GINE trained on tip statistics, scored w": ("gine", "a")}
    for row, (key, cls) in rows13.items():
        RULES[(f"Table 13 | {row}", "__columns__", None)] = {"cls": cls, "values": [V[f"{key}.ap"], V[f"{key}.auc"], V[f"{key}.tm_ap"]],
                                                           "src": RUNS.get(key, ENS.get(key)), "note": "stored scores / result.json"}
    un = J("data/models/v7/ablation_chain_union.json")["variants"]
    r("Table 13 | Tree model, set v4a", "0.807", "b", value=un["asof"]["time_matched"]["average_precision"],
      src="data/models/v7/ablation_chain_union.json",
      note=f"the fixed-parameter ablation run (AP {un['asof']['test_ap']:.4f}); member v_10_2 (used in e_6_1) has era-neutral "
           f"{V['tree_v4a.tm_ap']:.4f} = 0.809: the row mixes runs - state which model the row is")
    r("Table 13 | GINE trained with tip statistics, tested", "0.778", "c", "perturb.gine.asof.ap")
    r("Table 13 | SAGE+AE trained with tip statistics, tes", "0.799", "c", "perturb.sage.asof.ap")
    r("^x15", "0.017", "a", value=V["tree_v4a.ap"] - V["tree_v3.ap"]); r("^x15", "0.026", "a", value=V["tree_v4.ap"] - V["tree_v3.ap"])
    r("^x15", "55%", "b", value=(un["asof"]["time_matched"]["average_precision"] - un["base"]["time_matched"]["average_precision"])
      / (un["degree"]["time_matched"]["average_precision"] - un["base"]["time_matched"]["average_precision"]),
      src="data/models/v7/ablation_chain_union.json",
      note="ablation runs (base/degree/asof); with the ensemble members v_8_0/v_10_0/v_10_2 it is "
           f"{100 * (V['tree_v4a.tm_ap'] - V['tree_v3.tm_ap']) / (V['tree_v4.tm_ap'] - V['tree_v3.tm_ap']):.0f}%")
    r("^x15", "0.8297", "b", "x15.asof_seed_mean"); r("^x15", "0.0009", "b", "x15.asof_seed_sd")
    r("^x15", "0.846", "b", "x10.noov_base"); r("^x15", "0.851", "b", "x15.noov_asof")
    r("^x15", "0.778", "c", "perturb.gine.asof.ap"); r("^x15", "0.806", "a", "gine_typed.ap")
    r("^x15", "0.728", "c", "perturb.gine.asof.ap_no_overlap"); r("^x15", "0.799", "c", "perturb.sage.asof.ap")
    r("^x16", "0.862", "a", "e_8_1.ap", H); r("^x16", "0.836", "a", "e_6_1.ap", "changes when e_8_3..e_8_6 exist (W2)")
    # Table 14
    a = "Table 14 | Label expansion by co-spending: co-input"
    r(a, "48,199", "b", value=48199, note="topup_v6.log '48199 addresses'", src="data/models/v6/topup_v6.log")
    r(a, "0.812", "b", "base_v3.ap_v6"); r(a, "0.755", "b", "cospend.ap"); r(a, "0.789", "b", "cospend.ap_w03")
    r(a, "0.3", "e", value=0.3, note="weight setting")
    a = "Table 14 | Reweighting white addresses (6 variants"
    r(a, "6", "b", "reweight.variants", "stored JSON has 7 non-base variants", status="changed")
    r(a, "0.811", "b", "reweight.min", "range of the six variants other than 'exchange customers dropped' (0.8086-0.8121): "
      "one variant (excust_x0.5_recent_x2) is 0.809, so 'five at 0.811-0.812' holds only for five of six")
    r(a, "0.812", "b", "reweight.max"); r(a, "0.789", "b", "reweight.drop_excust")
    a = "Table 14 | Hub counts: in how many dataset graphs a"
    r(a, "0.812", "b", "base_v3.ap_v6"); r(a, "0.84", "b", "hub.ap_counterparty", "two runs: 0.8396 (ablation_counterparty) / 0.8391 (hub_leak_check)")
    r(a, "0.755", "b", "hub.ap_train")
    a = "Table 14 | Exposure to 123,120 known anomaly addres"
    r(a, "123,120", "b", "exposure.known"); r(a, "+0.002", "b", "exposure.gain")
    a = "Table 14 | Family balancing in the networks (weight"
    r(a, "−0.007", "a", "sage_fb.delta", "v_8_2 - v_8_0 (seed 42) = -0.0094; against the 3-seed mean of v_8_0 (0.8104) it is "
      "-0.0074: the paper used the seed mean - say so")
    r(a, "−0.0015", "a", "ens_fb.delta", f"e_4_4 (both GNNs balanced) - e_4_0 = {V['ens_fb.delta']:+.4f} (seed 42); against the S2 "
      f"seed mean {V['e_4_4.ap'] - V['S2.mean']:+.4f}; e_4_3 (SAGE+AE only) {V['ens_fb.delta_43']:+.4f}")
    a = "Table 14 | Larger graphs extending beyond the count"
    r(a, "17,250", "d", note="pilot graphs (index/pilot.py selection; W1 11b)", status="verified-from-stored-log", src="data/models/pilot")
    r(a, "0.701", "d", "pilot.hop1"); r(a, "0.686", "d", "pilot.hop15", "hop15 is the same graph + per-node chain context, not larger (W1 11b)")
    r(a, "0.707", "d", "pilot.hop2")
    r("Table 14 | Era-balanced training", "+0.003", "d", note="no run, script or log found (W5 audit)", status="not-recomputable")
    a = "Table 14 | Strong family balancing ($n^{-1/2}$, sel"
    r(a, "−0.03", "d", value=V["d1.fb_delta.sage"], note=f"D1 fb - plain AP: GraphSAGE {V['d1.fb_delta.sage']:+.3f}, SAGE+AE "
      f"{V['d1.fb_delta.sage_autoencoder']:+.3f}, GAT {V['d1.fb_delta.gat']:+.3f}, GCN {V['d1.fb_delta.gcn']:+.3f} (GCN AP did not improve)",
      src="data/models/{sage,sage_autoencoder,gat,gcn}/v_4_0[_fb]")
    r(a, "−0.04", "d", value=V["d1.fb_delta.gat"], note="GAT", src="data/models/gat/v_4_0_fb")
    r(a, "1.2%", "d", note="false-alarm rates of the D1 fb runs not located in test.jsonl", status="not-recomputable")
    r(a, "2.2%", "d", note="see 1.2%", status="not-recomputable")
    a = "Table 14 | Chain degree as graph-level input of the"
    r(a, "+0.007", "a", value=min(V["gnn_degree.gine"], V["gnn_degree.sage"]), note="v_10_0 - v_8_0 per network (exact 0.0076 / 0.0078)")
    r(a, "0.008", "a", value=max(V["gnn_degree.gine"], V["gnn_degree.sage"]))
    r(a, "0.843", "a", "e_6_3.ap", "e_6_3 (f4 GNNs replace f3), S3 0.843"); r(a, "0.848", "a", "e_7_6.ap", "e_7_6, S4 0.848")
    a = "Table 14 | Other combiners: other regularisation, p"
    if Path("reports/combiners_e_8_1.json").exists():
        cb = J("reports/combiners_e_8_1.json")
        lo, hi = cb["chosen_test_ap_range"]
        r(a, "0.8612", "a", value=lo, src="reports/combiners_e_8_1.json (report/combiners.py)",
          note="test AP of each combiner family at its validation-chosen setting (LR L2/L1/unpenalised, degree-2 LR, "
               "disagreement features, HGB); range over all grid settings "
               f"{cb['all_settings_test_ap_range'][0]:.4f}-{cb['all_settings_test_ap_range'][1]:.4f}")
        r(a, "0.8620", "a", value=hi, src="reports/combiners_e_8_1.json (report/combiners.py)",
          note=f"best on validation: {cb['best_on_validation']['family']} {cb['best_on_validation']['setting']} "
               f"(OOF {cb['best_on_validation']['valid_oof_ap']:.4f} vs 0.8651 for LR C=1; within 0.003 -> equivalent, LR kept)")
    else:
        r(a, "0.8612", "a", note="headroom script lost; run report/combiners.py", status="not-recomputable")
        r(a, "0.8620", "a", note="see 0.8612", status="not-recomputable")
    r("^x18", "200", "e", value=200, note="co-spender cap (setting)")
    r("^x18", "71%", "b", "cospend.below05", "n-weighted share of co-spend labels scored < 0.5 by the v5 model")
    r("^x18", "0.5", "e", value=0.5)
    r("^x18", "0.24", "b", "cospend.median_min", f"per-category medians {V['cospend.median_min']:.2f}-{V['cospend.median_max']:.2f}; "
      "pooled median not stored", status="verified-from-stored-log")
    r("^x18", "11", "b", "cospend.base_below_min", pct=True); r("^x18", "23%", "b", "cospend.base_below_max")
    # §9
    r("^s1", "0.976", "d", "d1.best_net"); r("^s1", "84", "d", note="D1 audit (Cerber+Locky share) not located", status="not-recomputable")
    r("^s1", "87%", "d", note="see 84", status="not-recomputable")
    r("^s1", "90%", "d", note="D1 audit (two-transaction share) not located", status="not-recomputable")
    r("^s1", "0.95", "d", "d1.tree_min"); r("^s1", "0.96", "d", "d1.tree_max")
    r("^s1", "0.30", "d", note="D1 AP without Cerber/Locky range: per-run test.jsonl not parsed for this field", status="not-recomputable")
    r("^s1", "0.58", "d", note="see 0.30", status="not-recomputable")
    t15 = {"D1": ("79,298", "17,411", "16,658", "15.1%", "0.976"), "D2": ("181,323", "39,647", "37,053", "15.7%", "0.677"),
           "D3": ("188,191", "35,163", "34,523", "17.3%", "0.842")}
    for row, (tr_, va, te, sh, best) in t15.items():
        a = f"Table 15 | {row}"
        if row == "D1":
            for t in (tr_, va, te):
                r(a, t, "d", value=num(t), note="W1 8: split_all sizes", status="verified-from-stored-log", src="data/models/sage/train-gat_v_4_0_fb.log")
            r(a, sh, "d", note="D1 test anomaly share not located", status="not-recomputable")
            r(a, best, "d", "d1.best_net")
        else:
            k = row.lower()
            r(a, tr_, "d", f"{k}.train"); r(a, va, "d", f"{k}.valid"); r(a, te, "d", f"{k}.test"); r(a, sh, "d", f"{k}.test_share")
            r(a, best, "d", "d2.tree" if row == "D2" else "d3.ens")
    a = "Table 15 | D4"
    r(a, "263,219", "e", "split.train.graphs"); r(a, "44,482", "e", "split.valid.graphs"); r(a, "43,800", "e", "split.test.graphs")
    r(a, "14.5%", "e", "split.test.share"); r(a, "0.862", "a", "e_8_1.ap", H)
    r("^s2", "0.65", "d", "d2.all_min"); r("^s2", "0.68", "d", "d2.all_max"); r("^s2", "0.791", "d", "d3.tree")
    r("^s2", "0.842", "d", "d3.ens"); r("^s2", "0.812", "d", "d3.gine"); r("^s2", "0.828", "d", "d3.sage")
    r("^s3", "0.002", "d", value=V["d2.auc_max"] - V["d2.auc_min"], note="D2 layer spread (ROC AUC)")
    r("^s3", "0.870", "d", "d2.auc_min"); r("^s3", "0.872", "d", "d2.auc_max")
    r("^s3", "0.027", "d", value=V["d2.ap_max"] - V["d2.ap_min"], note="exact spread 0.0277 (0.027 from rounded ends)")
    r("^s3", "0.646", "d", "d2.ap_min"); r("^s3", "0.673", "d", "d2.ap_max"); r("^s3", "34", "e", value=34)
    r("^s3", "0.677", "d", "d2.tree"); r("^s3", "0.006", "a", value=V["sage.ap"] - V["tree_v5.ap"], status="same",
                                         note="bound 'within 0.006' holds (0.0053)")
    r("^s3", "0.007", "a", value=min(V["gnn_degree.gine"], V["gnn_degree.sage"]))
    r("^s3", "0.008", "a", value=max(V["gnn_degree.gine"], V["gnn_degree.sage"]))
    r("^s3", "0.036", "a", value=min(V["sage.ap"] - V["sage_typed.ap"], V["gine.ap"] - V["gine_typed.ap"]),
      note="exact per-node gains 0.0353 (SAGE+AE) / 0.0415 (GINE); 0.036-0.041 come from rounded values")
    r("^s3", "0.041", "a", value=max(V["sage.ap"] - V["sage_typed.ap"], V["gine.ap"] - V["gine_typed.ap"]))
    r("^s3", "0.08", "c", value=V["perturb.sage.exact.ap"] - V["perturb.sage.shuffle.ap"])
    r("^s3", "0.10", "c", value=V["perturb.gine.exact.ap"] - V["perturb.gine.shuffle.ap"])
    r("^s4", "497", "a", "t16.exchange.n"); r("^s4", "456", "a", "t16.lightning.n"); r("^s4", "0.30%", "a", "t16.exchange_customer.far")
    r("^s4", "166", "a", "t16.miner.n"); r("^s4", "256", "a", "s4.random_fa"); r("^s4", "280", "a", "s4.total_fa")
    r("^s4", "2020", "e", value=None, status="same"); r("^s4", "2022", "e", value=None, status="same")
    ob = J("data/models/audit/origin_breakdown_e_4_0.json")["whites_by_batch"]
    fr = [ob[f"white_{y}_v2"]["false_alarm_rate"] for y in (2020, 2021, 2022)]
    r("^s4", "1.0", "a", value=min(fr), pct=True, src="data/models/audit/origin_breakdown_e_4_0.json",
      note=f"by white sampling batch 2020_v2-2022_v2; by graph year (graph_meta) {100*V['s4.random_2020_2022_min']:.2f}-"
           f"{100*V['s4.random_2020_2022_max']:.2f}%")
    r("^s4", "1.1%", "a", value=max(fr), src="data/models/audit/origin_breakdown_e_4_0.json", note="see 1.0")
    r("^s4", "0.812", "b", "base_v3.ap_v6"); r("^s4", "0.789", "b", "reweight.drop_excust")
    r("^s4", "25%", "e", "train.excust_share")
    r("Table 16 caption", "1,000", "e", value=1000)
    t16 = {"Random sample from the chain": ("s4.random_n", "s4.random_fa", "t16.random.far"),
           "Exchange customers": ("t16.exchange_customer.n", "t16.exchange_customer.fa", "t16.exchange_customer.far"),
           "Exchanges": ("t16.exchange.n", "t16.exchange.fa", "t16.exchange.far"),
           "Lightning nodes": ("t16.lightning.n", "t16.lightning.fa", "t16.lightning.far"),
           "Miners": ("t16.miner.n", "t16.miner.fa", "t16.miner.far"),
           "Gambling, services, donations": ("t16.other.n", "t16.other.fa", "t16.other.far")}
    cells16 = {"Random sample from the chain": ("28,559", "256", "0.90%"), "Exchange customers": ("7,737", "23", "0.30%"),
               "Exchanges": ("497", "0", "0%"), "Lightning nodes": ("456", "0", "0%"), "Miners": ("166", "0", "0%"),
               "Gambling, services, donations": ("23", "1", "4%")}
    for row, keys in t16.items():
        for token, key in zip(cells16[row], keys):
            r(f"Table 16 | {row}", token, "a", key, "e_4_0 at its threshold; white kinds from runs/graph_meta.npz (W4 check agrees)")
    r("^s5", "21", "a", "s5.flag_min", pct=True); r("^s5", "29%", "a", "s5.flag_max")
    r("^s5", "83", "a", "s5.both_min", pct=True); r("^s5", "86%", "a", "s5.both_max")
    r("^s5", "255", "e", "cat.theft"); r("^s5", "43", "e", "cat.terrorism"); r("^s5", "34", "e", "cat.sanctions")
    r("^s5", "70%", "a", "s5.small_max", "bound 'below 70%' holds: max flag+review recall of theft/terrorism/sanctions (S2) = 68.2%",
      status="same")
    r("^s5", "28.8%", "a", "e_8_1.review_anom_share"); r("^s5", "1%", "e", value=0.01, occ=0)
    r("^s5", "2%", "a", "e_8_1.review_prec_base1"); r("^s5", "0.921", "a", "e_8_1.precision", H)
    r("^s5", "0.41", "a", "e_8_1.prec_base1"); r("^s5", "1%", "e", value=0.01, occ=1)
    r("^s6", "2%", "d", "d1.holdout.Cerber.recall"); r("^s6", "0.71", "d", "d1.holdout.Cerber.ap")
    r("^s6", "0.39", "d", "d1.holdout.Cerber.base"); r("^s6", "87%", "d", "d1.holdout.Locky.recall")
    r("^s6", "32%", "d", "d1.holdout.CryptoWall-CryptoLocker-CryptXXX.recall")
    r("^s6", "22", "a", value=22, note="families Theft 86, RomanceScam 65, Clipper 59, Terrorism 24, OFAC 22 (e_8_1 per_family)", src="data/models/v8/ensemble/e_8_1")
    r("^s6", "86", "e", value=86, note="Theft family 86 test graphs (e_8_1 per_family)")
    # §10-11
    r("^l1", "0.836", "a", "e_6_1.ap", "changes with W2")
    r("^l2", "0.0006", "a", "S3.sd", "S2-S4 SD 0.0006 each"); r("^l2", "0.0015", "a", "S1.sd")
    r("^l2", "0.002", "a", "gnnseed.sd_min", "SD over seeds 42/43/44 of the f3 and f2 networks (ranges are 0.004-0.013)")
    r("^l2", "0.007", "a", "gnnseed.sd_max", occ=0)
    r("^l2", "0.0003", "a", "S2net.sd"); r("^l2", "0.005", "a", "gnnseed.avggain_min",
                                           "AP of the 3-seed mean logit - mean single-seed AP (vs seed 42 alone: 0.0004-0.0045)")
    r("^l2", "0.007", "a", "gnnseed.avggain_max", occ=1)
    r("^l3", "2016", "e", value=None, status="same"); r("^l3", "2017", "e", value=None, status="same")
    r("^l3", "0.31", "a", "year.late_min"); r("^l3", "0.61", "a", "year.late_max"); r("^l3", "31%", "e", "cerber_locky_share")
    r("^l3", "0.738", "a", "e_8_1.wodom", H); r("^l3", "0.21", "a", "e_8_1.macro", H); r("^l3", "2,503", "a", "e_8_1.misses")
    r("^l3", "73%", "a", "misses_outside_tops"); r("^l3", "4,191", "a", "e_8_1.flagged")
    r("^l5", "1,000", "e", value=1000); r("^l5", "1,113", "b", value=1113, note="ablation_tabular train_counts capped",
                                          src="data/models/v6/ablation_tabular.json")
    r("^l5", "0.812", "b", "base_v3.ap_v6"); r("^l5", "0.811", "b", "capped.ap"); r("^l5", "82%", "e", "test.overlap_share")
    r("^l5", "7,963", "e", "test.noov"); r("^l5", "19%", "d", "d3.exposed_share")
    r("^l5", "0.938", "d", "d3.auc_exposed"); r("^l5", "0.937", "d", "d3.auc_unexposed")
    r("^l6", "0.38", "b", "x10.corr"); r("^l6", "+0.026", "a", value=V["tree_v4.ap"] - V["tree_v3.ap"]); r("^l6", "+0.015", "b", "x10.year_gain")
    r("^c1", "351,501", "e", "split.total.graphs")
    r("^c2", "0.98", "d", "d1.best_net"); r("^c2", "0.68", "d", "d2.tree", "D2 best (tree v1 0.677)")
    r("^c2", "0.027", "d", value=V["d2.ap_max"] - V["d2.ap_min"], note="exact 0.0277")
    r("^c2", "0.037", "a", value=V["e_8_1.ap"] - V["e_4_0.ap"])
    r("^c2", "0.001", "a", value=V["sage.ap"] - V["gine.ap"], note="exact 0.00046; 0.001 from rounded 0.848 - 0.847")


def is_notation(anchor, token, quote, k):
    if anchor.startswith("Contribution") and k == 0:
        return "list number"
    if re.search(r"(BY|GPL-)\s*$", quote.split(token)[0]) and token in ("4.0", "3.0"):
        return "licence version"
    if re.search(r"BABD-\s*$", quote.split(token)[0]):
        return "dataset name"
    if anchor == "^m0":
        return "section number"
    if anchor in ("^q1", "^d9", "^m11", "^m12", "^m14", "^x6b") and token in ("0", "1") and "$" in quote:
        if not (anchor == "^m12" and token == "0" and "penalty" in quote) and not (anchor == "^m14" and "C =" in quote):
            return "formula index"
    if anchor == "^d11" and token in ("3600", "24"):
        return "formula constant"
    if "Table 8" in anchor and token == "10":
        return "power base (10^x)"
    if "Table 14" in anchor and token in ("-1", "4", "2") and "n^{" in quote:
        return "exponent in n^{-1/k}"
    if anchor == "^x6b" and token == "1":
        return "formula constant"
    return None


def main(out):
    test = load_values()
    rules()
    rows, dropped = [], Counter()
    snapshot = "reports/paper_snapshot.md"
    occ = Counter()
    for item in extract(snapshot):
        anchor, token, quote, k = item["anchor"], item["token"], item["quote"], item["k"]
        reason = is_notation(anchor, token, quote, k)
        if reason:
            dropped[reason] += 1
            NOTATION.append((anchor, token, reason))
            continue
        o = occ[(anchor, token)]
        occ[(anchor, token)] += 1
        rule = RULES.get((anchor, token, o)) or RULES.get((anchor, token, None))
        row = {"anchor": anchor, "line": item["line"], "quote": " ".join(quote.split()[:12]), "paper_value": token,
               "recomputed_value": "", "class": "", "source_run": "", "status": "", "note": ""}
        if rule is None and (anchor, "__columns__", None) in RULES:
            spec = RULES[(anchor, "__columns__", None)]
            index = item_index(anchor, item)  # position among the decimal result cells of the row
            values = spec["values"]
            if index is not None and index < len(values):
                rule = {"cls": spec["cls"], "value": values[index], "key": None, "note": spec["note"], "status": None,
                        "pct": None, "src": spec["src"]}
        if rule is None:
            if LIT.search(anchor):
                rule = {"cls": "f", "value": None, "key": None, "note": "", "status": "literature", "pct": None, "src": ""}
            else:
                rule = {"cls": "?", "value": None, "key": None, "note": "UNMAPPED", "status": "not-recomputable", "pct": None,
                        "src": ""}
        value = rule.get("value") if rule.get("key") is None else V.get(rule["key"])
        src = rule.get("src") or (SRC.get(rule["key"], "") if rule.get("key") else "")
        status = rule.get("status")
        shown = None
        if status is None:
            st, shown = compare(token, value, rule.get("pct"))
            status = st or "not-recomputable"
            if rule["cls"] in ("b", "c", "d") and status == "same":
                status = "verified-from-stored-log"
        elif value is not None and not isinstance(value, str):
            _, shown = compare(token, value, rule.get("pct"))
        if shown is not None:
            row["recomputed_value"] = f"{shown:.6g}" if isinstance(shown, float) else str(shown)
        row.update({"class": rule["cls"], "source_run": src, "status": status, "note": rule.get("note", "")})
        rows.append(row)
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["anchor", "line", "quote", "paper_value", "recomputed_value", "class",
                                                    "source_run", "status", "note"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"numbers": len(rows), "dropped_notation": dict(dropped), "by_class": dict(Counter(r["class"] for r in rows)),
               "by_status": dict(Counter(r["status"] for r in rows)),
               "by_class_status": {f"{c}/{s}": n for (c, s), n in sorted(Counter((r["class"], r["status"]) for r in rows).items())}}
    Path(out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    for r in rows:
        if r["status"] in ("changed", "rounding") or r["class"] == "?":
            print(f"{r['status']:9s} {r['anchor']:45s} {r['paper_value']:>9s} -> {r['recomputed_value']:>10s}  {r['note'][:90]}")


_SEEN = Counter()


def item_index(anchor, item):
    """Index of a decimal result cell among the not-otherwise-mapped decimal cells of a table row, in order."""
    if not re.fullmatch(r"\d+\.\d+%?", item["token"]):
        return None
    _SEEN[anchor] += 1
    return _SEEN[anchor] - 1


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reports/paper_number_diff.csv")
