"""Write the W2 (fresh-address track) configs of the paper run (plan v1.1 §5, C2, C3, C5, C32).

Every config is derived from a published one by changing only the keys listed here, so a diff against
its base shows exactly what differs. Existing files are never overwritten unless --force is given
(allowed only while no run or ensemble has used the file).

GNN scoring configs: each points ``testing.model_path`` at its OWN directory under data/models/paper/
holding a read-only copy of the weights (``best.pt``), so that the stored scores of the published runs
(data/models/v8/gine_asof/v_12_1/scores_*.npz etc.) are never written or read by mistake (C5, C20). The
queue job copies the weights there and the produced scores are installed there as scores_<split>.npz.

    python data/models/paper/asof/make_configs.py [--gine-asof v12_1_exact|v12_2_exact] [--asof-table exact|approx] [--force]

--gine-asof: the GINE as-of member of the exact ladder rows (decision 0.4: v12_2_exact if re-scoring
v_12_1 on the exact table changes its validation AP by more than 0.003, otherwise v12_1_exact).
--asof-table approx: the fallback if the exact pass is cut: ensemble_paper_e_8_4_approx.json /
ensemble_paper_e_8_5_approx.json (approximate tables, published v4a pair, SAGE+AE v_12_1 on the approximate
table, GINE v_12_1 approximate scores); e_8_3 and the mirrors are the same in both modes; no v5a rows.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
EXACT_DIR = "/mnt/mydrive/validation-model/paper_run/asof_exact"
EXACT_TABLE = f"{EXACT_DIR}/node_chain_exact_v1.npy"
APPROX_TABLE = "node_chain_asof_v1.npy"
GINE_TIP = "models/gnn/gine/hyperparams_v8_nc.json"
GINE_ASOF = "models/gnn/gine/hyperparams_v8_nc_asof.json"
SAGE_TIP = "models/gnn/encoder/hyperparams_v8_nc.json"
ENSEMBLE_DIR = "./data/models/paper/ensemble"
RELIANCE = {  # W2.2 (C3): columns mean-replaced (train means of the approximate as-of table)
    "rate": ["lograte"],
    "recv": ["recv_share"],
    "rate_recv": ["lograte", "recv_share"],
}


def load(path):
    return json.loads((ROOT / path).read_text())


def gnn_scoring(base, version, run_dir, table):
    """A scoring-only copy of ``base``: same weights (copied into ``run_dir``), node table ``table``."""
    d = copy.deepcopy(load(base))
    d["meta"]["version"] = version
    d["dataset"]["node_chain_table"] = table
    d["testing"]["model_path"] = f"{run_dir}/best.pt"
    d["training"]["checkpoint_dir"] = run_dir.rsplit("/", 1)[0]  # never trained; run_dir = model_path parent
    return d


def gnn_training(base, version, checkpoint_dir, table):
    d = copy.deepcopy(load(base))
    d["meta"]["version"] = version
    d["dataset"]["node_chain_table"] = table
    d["training"]["checkpoint_dir"] = checkpoint_dir
    d["testing"]["model_path"] = f"{checkpoint_dir}/{version}/best.pt"
    return d


FEATURES_DIR = "/mnt/mydrive/validation-model/paper_run/features"  # W1 export + exact_asof_pass.py export-features


def tabular(base, version, feature_set, checkpoint_dir="./data/models/paper/tabular"):
    """Exact trees train from the exported matrices (train_tabular ``training.features_dir``, C17)."""
    d = copy.deepcopy(load(base))
    d["meta"]["version"] = version
    d["training"]["feature_set"] = feature_set
    d["training"]["features_dir"] = FEATURES_DIR
    d["training"]["checkpoint_dir"] = checkpoint_dir
    d["testing"]["model_path"] = f"{checkpoint_dir}/{version}/model.pkl"
    return d


T = [  # the S2 members common to e_6_0 and e_6_1
    ("sage_autoencoder_f3", "gnn", "models/gnn/encoder/hyperparams_v5_f3.json"),
    ("gine_f3", "gnn", "models/gnn/gine/hyperparams_v5_f3.json"),
    ("tabular_f3", "tabular", "models/tabular/hyperparams_v5_f3.json"),
    ("tabular_f3_fb", "tabular", "models/tabular/hyperparams_v5_f3_fb.json"),
    ("tabular", "tabular", "models/tabular/hyperparams_v4.json"),
]
TYPED_GNNS = {"sage_autoencoder_f3", "gine_f3"}


def ensemble(version, members):
    return {"version": version, "output_dir": ENSEMBLE_DIR, "threshold_criterion": "f0.5",
            "dominant_families": ["Cerber", "Locky"], "min_family_count": 10,
            "members": [{"name": n, "kind": k, "hyperparams": h} for n, k, h in members], "review_recall": 0.9}


def build(gine_asof, asof_table="exact"):
    files = {}
    # --- GNN scoring copies (approximate table, reliance check, exact table) ---
    files["models/gnn/gine/hyperparams_paper_v12_1_approx.json"] = gnn_scoring(
        GINE_ASOF, "v_12_1", "./data/models/paper/gine_asof/v_12_1_approx", APPROX_TABLE)
    for name, columns in RELIANCE.items():
        files[f"models/gnn/gine/hyperparams_paper_v12_1_rel_{name}.json"] = gnn_scoring(
            GINE_ASOF, "v_12_1", f"./data/models/paper/gine_asof/v_12_1_rel_{name}",
            {"table": APPROX_TABLE, "transform": {"kind": "mean_replace", "columns": columns, "means_from": "train"}})
    files["models/gnn/gine/hyperparams_paper_v12_1_exact.json"] = gnn_scoring(
        GINE_ASOF, "v_12_1", "./data/models/paper/gine_asof/v_12_1_exact", EXACT_TABLE)
    files["models/gnn/gine/hyperparams_paper_v12_0_on_exact.json"] = gnn_scoring(
        GINE_TIP, "v_12_0", "./data/models/paper/gine/v_12_0_on_exact", EXACT_TABLE)
    files["models/gnn/encoder/hyperparams_paper_sage_v12_0_on_exact.json"] = gnn_scoring(
        SAGE_TIP, "v_12_0", "./data/models/paper/sage_autoencoder/v_12_0_on_exact", EXACT_TABLE)
    # --- training: GINE exact retrain (decision 0.4), SAGE+AE as-of (approximate and exact table) ---
    files["models/gnn/gine/hyperparams_paper_v12_2_exact.json"] = gnn_training(
        GINE_TIP, "v_12_2", "./data/models/v8/gine_asof", EXACT_TABLE)
    files["models/gnn/encoder/hyperparams_v8_nc_asof.json"] = gnn_training(
        SAGE_TIP, "v_12_1", "./data/models/v8/sage_autoencoder_asof", APPROX_TABLE)
    files["models/gnn/encoder/hyperparams_v8_nc_asof_exact.json"] = gnn_training(
        SAGE_TIP, "v_12_2", "./data/models/v8/sage_autoencoder_asof", EXACT_TABLE)
    # --- exact v4a / v5a tree models (grids of v_10_2 / v_10_3 and v_11_0 / v_11_1) ---
    files["models/tabular/hyperparams_paper_v4a_exact.json"] = tabular("models/tabular/hyperparams_v7_f4a.json", "v_17_0", "v4a_exact")
    files["models/tabular/hyperparams_paper_v4a_exact_fb.json"] = tabular("models/tabular/hyperparams_v7_f4a_fb.json", "v_17_1", "v4a_exact")
    files["models/tabular/hyperparams_paper_v5a_exact.json"] = tabular("models/tabular/hyperparams_v7_f5.json", "v_17_2", "v5a_exact")
    files["models/tabular/hyperparams_paper_v5a_exact_fb.json"] = tabular("models/tabular/hyperparams_v7_f5_fb.json", "v_17_3", "v5a_exact")

    gine_member = {"v12_1_exact": "models/gnn/gine/hyperparams_paper_v12_1_exact.json",
                   "v12_2_exact": "models/gnn/gine/hyperparams_paper_v12_2_exact.json"}[gine_asof]
    sage_member = "models/gnn/encoder/hyperparams_v8_nc_asof_exact.json"
    v4a = [("tabular_f4a", "tabular", "models/tabular/hyperparams_v7_f4a.json"),
           ("tabular_f4a_fb", "tabular", "models/tabular/hyperparams_v7_f4a_fb.json")]
    v4ax = [("tabular_f4a_exact", "tabular", "models/tabular/hyperparams_paper_v4a_exact.json"),
            ("tabular_f4a_exact_fb", "tabular", "models/tabular/hyperparams_paper_v4a_exact_fb.json")]
    v5ax = [("tabular_f5a_exact", "tabular", "models/tabular/hyperparams_paper_v5a_exact.json"),
            ("tabular_f5a_exact_fb", "tabular", "models/tabular/hyperparams_paper_v5a_exact_fb.json")]
    v4 = [("tabular_f4", "tabular", "models/tabular/hyperparams_v7_f4.json"),
          ("tabular_f4_fb", "tabular", "models/tabular/hyperparams_v7_f4_fb.json")]
    gine_nc = ("gine_nc", "gnn", GINE_TIP)
    sage_nc = ("sage_autoencoder_nc", "gnn", SAGE_TIP)
    gine_ax = ("gine_nc_asof", "gnn", gine_member)
    sage_ax = ("sage_autoencoder_nc_asof", "gnn", sage_member)
    untyped = [m for m in T if m[0] not in TYPED_GNNS]
    # --- ladder (exact tables) and tip mirrors (C2) ---
    e = {
        # e_8_3 on the approximate tables, reading the copied v_12_1 scores (not data/models/v8/gine_asof/v_12_1)
        "e_8_3": T + v4a + [("gine_nc_asof", "gnn", "models/gnn/gine/hyperparams_paper_v12_1_approx.json")],
        "e_6_1x": T + v4ax,
        "e_8_3x": T + v4ax + [gine_ax],
        "e_8_4": T + v4ax + [gine_ax, sage_ax],
        "e_8_5": [sage_ax, gine_ax] + untyped + v4ax,
        "e_7_0a": T + v4ax + v5ax,
        "e_8_6": [sage_ax, gine_ax] + untyped + v4ax + v5ax,
        "e_9_3": T + v4 + [gine_nc],
        "e_9_4": T + v4 + [gine_nc, sage_nc],
        "e_9_5": [sage_nc, gine_nc] + untyped + v4,
    }
    if asof_table == "approx":
        # Fallback when the exact pass is cut (C4): approximate as-of tables everywhere, labelled
        # "approximately as-of"; no v5a. Distinct ids/files, so the exact configs stay untouched.
        gine_ap = ("gine_nc_asof", "gnn", "models/gnn/gine/hyperparams_paper_v12_1_approx.json")
        sage_ap = ("sage_autoencoder_nc_asof", "gnn", "models/gnn/encoder/hyperparams_v8_nc_asof.json")
        e = {"e_8_3": e["e_8_3"],
             "e_8_4_approx": T + v4a + [gine_ap, sage_ap],
             "e_8_5_approx": [sage_ap, gine_ap] + untyped + v4a,
             "e_9_3": e["e_9_3"], "e_9_4": e["e_9_4"], "e_9_5": e["e_9_5"]}
    for version, members in e.items():
        files[f"models/ensemble/ensemble_paper_{version}.json"] = ensemble(version, members)
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gine-asof", choices=("v12_1_exact", "v12_2_exact"), default="v12_1_exact")
    parser.add_argument("--asof-table", choices=("exact", "approx"), default="exact",
                        help="approx: fallback ladder on the approximate as-of tables (exact pass cut)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry", action="store_true", help="print the file list only")
    args = parser.parse_args(argv)
    files = build(args.gine_asof, args.asof_table)
    for path, content in files.items():
        target = ROOT / path
        text = json.dumps(content, indent=2) + "\n"
        if target.exists() and target.read_text() != text and not args.force:
            print(f"SKIP (exists, differs; --force to replace): {path}")
            continue
        if not args.dry:
            target.write_text(text)
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
