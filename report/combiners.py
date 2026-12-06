"""Other combiners for e_8_1 (Table 14 row "Other combiners"), from stored member scores only.

Every hyperparameter is chosen on legacy out-of-fold validation AP (StratifiedKFold 5, shuffle,
random_state 42, as evaluation/ensemble.py); the chosen setting is refit on all validation and
scored once on test. Test numbers of the non-chosen settings are reported for description only.

usage (working directory = main repository):
    python /home/sempai/Projects/vm-dev/report/combiners.py reports/combiners_e_8_1.json
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from evaluation import revalidate as R
from evaluation.families import WHITE

CONFIG = "models/ensemble/ensemble_v8_nc_replace.json"
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def disagreement(x, names):
    """Member logits plus spread features: SD and range over members, GNN mean minus tree mean."""
    gnn = [i for i, n in enumerate(names) if "nc" in n]
    tree = [i for i, n in enumerate(names) if n.startswith("tabular")]
    extra = np.stack([x.std(axis=1), x.max(axis=1) - x.min(axis=1), x[:, gnn].mean(axis=1) - x[:, tree].mean(axis=1)], axis=1)
    return np.hstack([x, extra])


def main(out):
    config = json.loads(Path(CONFIG).read_text())
    names, x, graph_names, labels, files = R.ensemble_members(config)
    y = {s: np.array([label != WHITE for label in labels[s]], dtype=int) for s in ("valid", "test")}
    feats = {"logits": lambda m: m, "disagreement": lambda m: disagreement(m, names)}
    families = {
        "lr_l2": [(f"C={c}", "logits", LogisticRegression(C=c, max_iter=2000)) for c in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)],
        "lr_l1": [(f"C={c}", "logits", LogisticRegression(C=c, penalty="l1", solver="liblinear", max_iter=2000))
                  for c in (0.01, 0.1, 1.0, 10.0)],
        "lr_unpenalised": [("none", "logits", LogisticRegression(C=np.inf, max_iter=5000))],
        "lr_degree2": [(f"C={c}", "logits", make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                                                          LogisticRegression(C=c, max_iter=5000)))
                       for c in (0.01, 0.1, 1.0)],
        "lr_disagreement": [(f"C={c}", "disagreement", make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)))
                            for c in (0.01, 0.1, 1.0, 10.0)],
        "hgb": [(f"lr={lr},leaves={leaves},l2={l2}", "logits",
                 HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2, max_iter=500,
                                                early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
                                                random_state=42))
                for lr in (0.03, 0.1) for leaves in (7, 31) for l2 in (0.0, 1.0)],
    }
    result = {"config": CONFIG, "members": names, "member_files": files, "selection": "legacy stratified 5-fold OOF validation AP",
              "families": {}}
    reference = None
    for family, settings in families.items():
        rows = []
        for label, feature, model in settings:
            started = time.time()
            xv, xt = feats[feature](x["valid"]), feats[feature](x["test"])
            oof = cross_val_predict(clone(model), xv, y["valid"], cv=FOLDS, method="predict_proba")[:, 1]
            fitted = clone(model).fit(xv, y["valid"])
            test = fitted.predict_proba(xt)[:, 1]
            rows.append({"setting": label, "features": feature, "valid_oof_ap": float(average_precision_score(y["valid"], oof)),
                         "test_ap": float(average_precision_score(y["test"], test)),
                         "test_roc_auc": float(roc_auc_score(y["test"], test)), "seconds": round(time.time() - started, 1)})
            if family == "lr_l2" and label == "C=1.0":
                reference = rows[-1]
        chosen = max(rows, key=lambda r: r["valid_oof_ap"])
        result["families"][family] = {"settings": rows, "chosen": chosen}
        print(f"{family:16s} chosen {chosen['setting']:28s} OOF {chosen['valid_oof_ap']:.4f} test {chosen['test_ap']:.4f} "
              f"(grid test {min(r['test_ap'] for r in rows):.4f}-{max(r['test_ap'] for r in rows):.4f})")
    alternatives = [f for f in result["families"] if f != "lr_l2" or True]
    chosen_tests = {f: v["chosen"]["test_ap"] for f, v in result["families"].items()}
    result["published_stacker"] = reference
    result["chosen_test_ap_range"] = [min(chosen_tests.values()), max(chosen_tests.values())]
    result["all_settings_test_ap_range"] = [min(r["test_ap"] for v in result["families"].values() for r in v["settings"]),
                                            max(r["test_ap"] for v in result["families"].values() for r in v["settings"])]
    best_oof = max(result["families"].items(), key=lambda kv: kv[1]["chosen"]["valid_oof_ap"])
    result["best_on_validation"] = {"family": best_oof[0], **best_oof[1]["chosen"]}
    Path(out).write_text(json.dumps(result, indent=1))
    print("published LR C=1:", reference)
    print("chosen-per-family test range", result["chosen_test_ap_range"], "all", result["all_settings_test_ap_range"])
    print("best on validation:", result["best_on_validation"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reports/combiners_e_8_1.json")
