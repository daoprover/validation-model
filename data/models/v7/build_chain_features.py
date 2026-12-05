"""Write the chain feature table of a split for the tabular/GNN feature sets v4 and v4a.

  degree: counterparty transaction counts up to block 975359 (chain_degree.py)  -> chain_degree_v1.npz (v4)
  asof:   counts estimated as of the graph's last transaction, plus counterparty age
          (chain_degree.py + chain_span.py)                                      -> chain_asof_v1.npz (v4a)
The table goes to <split root>/chain_features/ next to prune.pkl, because the counterparty rows
honour that split's pruned transactions. Columns: models.tabular.features.CHAIN_DEGREE / CHAIN_ASOF.
  activity: degree columns plus activity rate, lifetime and receive share
          (chain_degree.py + chain_span.py)                                      -> chain_degree_v2.npz (v5)
An existing table is never overwritten.
Usage: python data/models/v7/build_chain_features.py degree|asof|activity
"""
import logging
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from ablation_chain_degree import degree_aggregate, degree_features
from ablation_counterparty import SPLIT
from models.tabular.features import CHAIN_TABLES

KINDS = {"degree": "v4", "asof": "v4a", "activity": "v5"}


def activity_feature_table(logger):
    """Tip degree plus activity rate, lifetime and receive share (seeds_chain_shape.py, cached)."""
    from seeds_chain_shape import features

    stems, groups = features(logger)
    return stems, {**groups["degree"], **groups["rate"], **groups["life"], **groups["recv"]}


def asof_feature_table(logger):
    from sklearn.preprocessing import LabelEncoder

    from ablation_chain_asof import asof_aggregate, asof_features, block_times, year_to_unix
    from models.gnn.gat.hyperparams import GatHyperParams
    from models.gnn.gat.train_gat import cached_dataset, graph_cache
    from models.tabular.features import feature_table, to_matrix

    hp = GatHyperParams("models/tabular/hyperparams_v5_f3.json")
    cache = graph_cache(hp, logger)
    encoder = LabelEncoder().fit(["anomaly", "white"])
    times = np.maximum.accumulate(block_times(logger))
    graph_height = {}
    for name in ("train", "valid", "test"):
        dataset = cached_dataset(hp, getattr(hp.dataset, name), encoder, logger, cache)
        timed, columns = to_matrix(feature_table(dataset, logger=logger, feature_set="v3"), True, "v3")
        unix = year_to_unix(timed[:, columns.index("year_last")])
        height = np.searchsorted(times, unix, side="right") - 1.0
        height[np.isnan(unix)] = np.nan
        graph_height.update(zip([key[0] for key in dataset.keys], height.tolist()))
    stems, agg = asof_aggregate(graph_height, logger)
    return stems, asof_features(agg)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("chain-features")
    kind = sys.argv[1]
    file_name, columns = CHAIN_TABLES[KINDS[kind]]
    out = Path(SPLIT) / "chain_features" / file_name
    if out.exists():
        raise FileExistsError(f"{out} exists; chain feature tables are never overwritten")
    if kind == "degree":
        stems, agg = degree_aggregate(logger)
        feats = degree_features(agg)
    elif kind == "activity":
        stems, feats = activity_feature_table(logger)
    else:
        stems, feats = asof_feature_table(logger)
    missing = [c for c in columns if c not in feats]
    if missing:
        raise ValueError(f"features lack {missing}")
    values = np.stack([feats[c] for c in columns], axis=1).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, addresses=np.array(stems), names=np.array(columns), values=values)
    os.replace(tmp, out)
    logger.info("wrote %s: %d graphs x %d columns, %.1f%% missing values", out, *values.shape,
                100 * float(np.isnan(values).mean()))


if __name__ == "__main__":
    main()
