"""Out-of-fold tabular (v2 features) scores of every train graph of split v3, to find hard whites and hard anomalies."""
import logging, os, sys, json
from pathlib import Path
import numpy as np
os.chdir("/home/sempai/Projects/validation-model"); sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from models.gnn.gat.hyperparams import GatHyperParams
from models.gnn.gat.train_gat import cached_dataset, graph_cache
from models.tabular.features import feature_table, to_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("oof")
hp = GatHyperParams(Path("models/tabular/hyperparams_v3_f2.json"))
cache = graph_cache(hp, log)
ds = cached_dataset(hp, hp.dataset.train, LabelEncoder().fit(["anomaly", "white"]), log, cache)
rows = feature_table(ds, logger=log, feature_set="v2")
x, columns = to_matrix(rows, False, "v2")
raw = np.array(ds.raw_labels); y = (raw != "white").astype(int)
w = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (1 - y).sum()))
oof = np.zeros(len(y))
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=7).split(x, y)):
    est = HistGradientBoostingClassifier(max_iter=2000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=50,
                                         random_state=42, learning_rate=0.03, max_leaf_nodes=127, min_samples_leaf=50,
                                         l2_regularization=3.0, max_features=0.7)
    est.fit(x[a], y[a], sample_weight=w[a]); oof[b] = est.predict_proba(x[b])[:, 1]
    log.info("fold %s done (%s iterations)", k, est.n_iter_)
names = np.array([key[0] for key in ds.keys])
years = np.array([r.get("year_med", np.nan) for r in rows], dtype=float)
ntx = np.array([r.get("n_transactions", r.get("num_transactions", np.nan)) for r in rows], dtype=float)
np.savez("data/models/hard_mining/train_oof_tabular_v2.npz", names=names, labels=raw, scores=oof, years=years)
print("columns", columns[:60])
print("done")
