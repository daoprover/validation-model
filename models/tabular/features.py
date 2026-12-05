"""Per-graph tabular features from the tensor cache, for the gradient-boosting baseline.

By default only information the GNNs also see is used (``VISIBLE``): node and
edge aggregates, degrees and the time-of-day share. Absolute time (year),
holding time and the address type are excluded, because the GNNs never see
them; ``include_time=True`` adds them for analysis.

Features are cached per graph in ``<graph cache dir>/tabular_<feature set>.pkl``
(keyed like the graph cache, so new graphs are added and nothing is recomputed).
"""

import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import torch

FEATURE_VERSION = 1
VISIBLE = [
    "n_nodes", "n_edges", "n_tx", "n_addr", "addr_per_tx",
    "tgt_sent", "tgt_received", "tgt_ntx", "tgt_fees", "tgt_avgval", "tgt_balance_log", "tgt_balance_zero",
    "tgt_spend_deg", "tgt_recv_deg", "tgt_spend_frac",
    "coinbase_frac", "tx_fee_mean", "tx_fee_med", "tx_out_mean", "tx_out_max", "tx_avgout_mean",
    "tx_nin_mean", "tx_nout_mean", "tx_nin_max", "tx_nout_max",
    "edge_amount_mean", "edge_size_mean", "edge_size_max",
    "tgt_recv_amount_mean", "tgt_recv_amount_max", "tgt_recv_round_frac",
    "nbr_ntx_mean", "nbr_multi_frac", "frac_night",
]
TIME = ["year_first", "year_last", "year_med", "span_days", "hold_days", "frac_after_2019", "weekday_frac"]
# Feature set v2 adds wallet (co-spent inputs), counterparty, timing, amount and
# chain-shape features. None of them encodes the calendar year: timing uses gaps
# and lifetimes, not dates.
EXTRA_V2 = [
    "wallet_coinputs", "wallet_multi_input_frac", "wallet_coinput_ntx_mean", "wallet_coinput_ntx_max",
    "wallet_coinput_sent_mean", "wallet_inputs_per_spend",
    "cp_senders", "cp_receivers", "cp_repeat_sender_frac", "cp_repeat_receiver_frac", "cp_sender_ntx_mean",
    "cp_receiver_ntx_mean", "change_reuse_frac",
    "span_days", "hold_days", "gap_median_log", "gap_mean_log", "gap_cv", "burst_frac", "active_days",
    "tx_per_active_day",
    "recv_count", "recv_repeat_amount_frac", "recv_dust_frac", "recv_amount_cv", "sent_round_frac",
    "spend_two_output_frac", "spend_outputs_mean", "spend_batch_frac", "edges_per_node", "tx_degree_max",
]
VISIBLE_V2 = VISIBLE + EXTRA_V2
# Feature set v3 adds how the target is paid and how it pays on, aimed at scams and theft:
# the paying transactions (exchange batch withdrawals, personal wallets with change, fresh
# payers), the spread and concentration of received amounts, how fast received money moves
# on (latency, sweeps, peel chains, fresh destinations) and the hour-of-day spread.
EXTRA_V3 = [
    "recv_from_batch_frac", "recv_from_two_output_frac", "recv_payer_inputs_mean", "recv_payer_fresh_frac",
    "recv_amount_med_log", "recv_amount_iqr_log", "recv_top_share", "recv_gini", "recv_first_day_share",
    "spend_latency_med_log", "fast_spend_frac", "spend_sweep_frac", "spend_peel_frac", "spend_to_fresh_frac",
    "recv_spend_ratio_log", "drain_lag_log", "hour_entropy",
]
VISIBLE_V3 = VISIBLE_V2 + EXTRA_V3
FEATURE_SETS = ("v1", "v2", "v3", "v4", "v4a", "v5")
FRESH_NTX = float(np.log1p(2))  # node feature 2 is log1p(num_transactions): "fresh" = in at most 2 transactions


def _year(timestamp):
    moment = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    return moment.year + moment.timetuple().tm_yday / 366.0


def record_features(record):
    """Feature dict of one cached record (``dataset/graph_cache.py`` format)."""
    x = record["x"].numpy().astype(np.float64)
    node_type = record["node_type"].numpy()
    target = int(record["target"])
    src, dst = record["edge_index"].numpy()
    values = record["edge_values"].numpy().astype(np.float64)
    timestamps = record["timestamp"].numpy().astype(np.float64)
    n = x.shape[0]
    is_tx = node_type == 1
    f = {"n_nodes": n, "n_edges": len(src), "n_tx": int(is_tx.sum()), "n_addr": int((~is_tx).sum())}
    f["addr_per_tx"] = f["n_addr"] / max(f["n_tx"], 1)
    nan = np.nan
    for i, name in enumerate(["sent", "received", "ntx", "fees", "avgval"]):
        f[f"tgt_{name}"] = x[target, i] if target >= 0 else nan
    if target >= 0:
        balance = np.expm1(x[target, 1]) - np.expm1(x[target, 0])
        f["tgt_balance_log"] = np.sign(balance) * np.log1p(abs(balance))
        f["tgt_balance_zero"] = float(abs(balance) < 1)
    spends, receives = src == target, dst == target
    f["tgt_spend_deg"], f["tgt_recv_deg"] = int(spends.sum()), int(receives.sum())
    f["tgt_spend_frac"] = f["tgt_spend_deg"] / max(f["tgt_spend_deg"] + f["tgt_recv_deg"], 1)
    known = timestamps > 0
    if known.any():
        k = timestamps[known]
        f["frac_night"] = float(((k % 86400) // 3600 < 6).mean())
        f["year_first"], f["year_last"], f["year_med"] = _year(k.min()), _year(k.max()), _year(float(np.median(k)))
        f["span_days"] = (k.max() - k.min()) / 86400
        f["frac_after_2019"] = float((k >= 1546300800).mean())
        f["weekday_frac"] = float((((k // 86400) + 4) % 7 < 5).mean())
        received_at, spent_at = timestamps[receives & known], timestamps[spends & known]
        if received_at.size and spent_at.size:
            f["hold_days"] = (spent_at.min() - received_at.min()) / 86400
    tx = x[is_tx]  # transaction nodes: [total_out, total_in, 1, fee, avg_out]
    if tx.size:
        f["coinbase_frac"] = float((tx[:, 1] == 0).mean())
        f["tx_fee_mean"], f["tx_fee_med"] = tx[:, 3].mean(), float(np.median(tx[:, 3]))
        f["tx_out_mean"], f["tx_out_max"], f["tx_avgout_mean"] = tx[:, 0].mean(), tx[:, 0].max(), tx[:, 4].mean()
        tx_in = np.bincount(dst[is_tx[dst]], minlength=n)[is_tx]
        tx_out = np.bincount(src[is_tx[src]], minlength=n)[is_tx]
        f["tx_nin_mean"], f["tx_nout_mean"] = tx_in.mean(), tx_out.mean()
        f["tx_nin_max"], f["tx_nout_max"] = tx_in.max(), tx_out.max()
    if values.size:
        f["edge_amount_mean"], f["edge_size_mean"], f["edge_size_max"] = (
            values[:, 0].mean(), values[:, 2].mean(), values[:, 2].max())
        received = values[receives, 0]
        if received.size:
            f["tgt_recv_amount_mean"], f["tgt_recv_amount_max"] = received.mean(), received.max()
            f["tgt_recv_round_frac"] = float((np.round(np.expm1(received)) % 100000 == 0).mean())
    others = ~is_tx
    if target >= 0:
        others[target] = False
    if others.any():
        f["nbr_ntx_mean"] = x[others, 2].mean()
        f["nbr_multi_frac"] = float((x[others, 2] > np.log1p(1.5)).mean())
    return f


def graph_feature_tensor(record, feature_set="v1"):
    """``[1, columns]`` model input of a record: signed log1p of the visible features, missing -> 0."""
    row = _RECORD_FEATURES[feature_set](record)
    values = np.array([row.get(column, np.nan) for column in _COLUMNS[feature_set]], dtype=np.float64)
    values = np.nan_to_num(np.sign(values) * np.log1p(np.abs(values)), nan=0.0, posinf=0.0, neginf=0.0)
    return torch.tensor(values, dtype=torch.float).unsqueeze(0)


def _log(value):
    return float(np.log1p(max(value, 0.0)))


def record_features_v2(record):
    """``record_features`` plus the ``EXTRA_V2`` wallet, counterparty, timing, amount and shape features."""
    f = record_features(record)
    x = record["x"].numpy().astype(np.float64)
    node_type = record["node_type"].numpy()
    target = int(record["target"])
    src, dst = record["edge_index"].numpy()
    values = record["edge_values"].numpy().astype(np.float64)
    timestamps = record["timestamp"].numpy().astype(np.float64)
    n = x.shape[0]
    is_tx = node_type == 1
    inputs = ~is_tx[src] & is_tx[dst]  # address -> transaction (spent output)
    outputs = is_tx[src] & ~is_tx[dst]  # transaction -> address (received output)
    tx_inputs = np.bincount(dst[inputs], minlength=n)
    tx_outputs = np.bincount(src[outputs], minlength=n)
    f["edges_per_node"] = len(src) / max(n, 1)
    f["tx_degree_max"] = _log(float((tx_inputs + tx_outputs)[is_tx].max()) if is_tx.any() else 0.0)
    if target < 0:
        return f
    spend_tx = np.unique(dst[inputs & (src == target)])
    recv_tx = np.unique(src[outputs & (dst == target)])
    in_spend = np.zeros(n, dtype=bool)
    in_spend[spend_tx] = True
    in_recv = np.zeros(n, dtype=bool)
    in_recv[recv_tx] = True

    # Wallet: addresses spent together with the target (common-input ownership).
    co_edges = inputs & in_spend[dst] & (src != target)
    coinputs = np.unique(src[co_edges])
    f["wallet_coinputs"] = _log(len(coinputs))
    if len(spend_tx):
        f["wallet_multi_input_frac"] = float((tx_inputs[spend_tx] > 1).mean())
        f["wallet_inputs_per_spend"] = float(tx_inputs[spend_tx].mean())
        f["spend_two_output_frac"] = float((tx_outputs[spend_tx] == 2).mean())
        f["spend_outputs_mean"] = float(tx_outputs[spend_tx].mean())
        f["spend_batch_frac"] = float((tx_outputs[spend_tx] > 10).mean())
        f["change_reuse_frac"] = float(in_recv[spend_tx].mean())
    if len(coinputs):
        f["wallet_coinput_ntx_mean"] = float(x[coinputs, 2].mean())
        f["wallet_coinput_ntx_max"] = float(x[coinputs, 2].max())
        f["wallet_coinput_sent_mean"] = float(x[coinputs, 0].mean())

    # Counterparties: who pays the target, whom the target pays, and how often they repeat.
    sender_edges = inputs & in_recv[dst] & (src != target)
    receiver_edges = outputs & in_spend[src] & (dst != target)
    for name, edges, column in (("sender", sender_edges, src), ("receiver", receiver_edges, dst)):
        parties, counts = np.unique(column[edges], return_counts=True)
        f[f"cp_{name}s"] = _log(len(parties))
        if len(parties):
            f[f"cp_repeat_{name}_frac"] = float((counts > 1).mean())
            f[f"cp_{name}_ntx_mean"] = float(x[parties, 2].mean())

    # Timing of the target's own transactions (gaps, not dates).
    own = np.union1d(spend_tx, recv_tx)
    tx_time = np.zeros(n, dtype=np.float64)  # a transaction's time is the time on its edges
    timed = timestamps > 0
    tx_end = np.where(is_tx[src], src, dst)[timed]
    tx_time[tx_end] = timestamps[timed]
    times = np.sort(tx_time[own][tx_time[own] > 0])
    if times.size:
        days = np.unique(times // 86400)
        f["span_days"] = (times[-1] - times[0]) / 86400
        f["active_days"] = _log(len(days))
        f["tx_per_active_day"] = len(times) / len(days)
    if times.size > 1:
        gaps = np.diff(times) / 86400
        f["gap_median_log"] = _log(float(np.median(gaps)))
        f["gap_mean_log"] = _log(float(gaps.mean()))
        f["gap_cv"] = float(gaps.std() / gaps.mean()) if gaps.mean() > 0 else 0.0
        f["burst_frac"] = float((gaps < 1 / 24).mean())
    received_at, spent_at = tx_time[recv_tx], tx_time[spend_tx]
    received_at, spent_at = received_at[received_at > 0], spent_at[spent_at > 0]
    if received_at.size and spent_at.size:
        f["hold_days"] = (spent_at.min() - received_at.min()) / 86400

    # Amounts: repeated payment sizes (fixed ransoms), dust, round amounts.
    received = np.round(np.expm1(values[outputs & (dst == target), 0]))
    f["recv_count"] = _log(len(received))
    if received.size:
        _, repeats = np.unique(received, return_counts=True)
        f["recv_repeat_amount_frac"] = float(repeats[repeats > 1].sum() / received.size)
        f["recv_dust_frac"] = float((received < 10_000).mean())
        f["recv_amount_cv"] = float(received.std() / received.mean()) if received.mean() > 0 else 0.0
    sent = np.round(np.expm1(values[inputs & (src == target), 0]))
    if sent.size:
        f["sent_round_frac"] = float((sent % 100_000 == 0).mean())
    return f


def _gini(amounts):
    amounts = np.sort(amounts)
    total = amounts.sum()
    if amounts.size < 2 or total <= 0:
        return 0.0
    ranks = np.arange(1, amounts.size + 1)
    return float((2 * (ranks * amounts).sum()) / (amounts.size * total) - (amounts.size + 1) / amounts.size)


def record_features_v3(record):
    """``record_features_v2`` plus the ``EXTRA_V3`` payer, amount-shape and cash-out features."""
    f = record_features_v2(record)
    target = int(record["target"])
    if target < 0:
        return f
    x = record["x"].numpy().astype(np.float64)
    node_type = record["node_type"].numpy()
    src, dst = record["edge_index"].numpy()
    values = record["edge_values"].numpy().astype(np.float64)
    timestamps = record["timestamp"].numpy().astype(np.float64)
    n = x.shape[0]
    is_tx = node_type == 1
    inputs = ~is_tx[src] & is_tx[dst]
    outputs = is_tx[src] & ~is_tx[dst]
    tx_inputs = np.bincount(dst[inputs], minlength=n)
    tx_outputs = np.bincount(src[outputs], minlength=n)
    spend_tx = np.unique(dst[inputs & (src == target)])
    recv_tx = np.unique(src[outputs & (dst == target)])
    tx_time = np.zeros(n, dtype=np.float64)
    timed = timestamps > 0
    tx_time[np.where(is_tx[src], src, dst)[timed]] = timestamps[timed]

    # Paying transactions: exchange withdrawals are batches, personal wallets pay with change.
    if len(recv_tx):
        f["recv_from_batch_frac"] = float((tx_outputs[recv_tx] > 10).mean())
        f["recv_from_two_output_frac"] = float((tx_outputs[recv_tx] == 2).mean())
        f["recv_payer_inputs_mean"] = float(tx_inputs[recv_tx].mean())
        in_recv = np.zeros(n, dtype=bool)
        in_recv[recv_tx] = True
        payers = np.unique(src[inputs & in_recv[dst] & (src != target)])
        if len(payers):
            f["recv_payer_fresh_frac"] = float((x[payers, 2] <= FRESH_NTX).mean())

    # Received amounts: spread and concentration (one large theft vs many victim payments).
    receive_edges = outputs & (dst == target)
    received = np.expm1(values[receive_edges, 0])
    if received.size:
        logs = np.log1p(np.maximum(received, 0.0))
        f["recv_amount_med_log"] = float(np.median(logs))
        f["recv_amount_iqr_log"] = float(np.subtract(*np.percentile(logs, [75, 25])))
        total = received.sum()
        if total > 0:
            f["recv_top_share"] = float(received.max() / total)
            f["recv_gini"] = _gini(received)
            received_time = tx_time[src[receive_edges]]
            if (received_time > 0).any():
                first = received_time[received_time > 0].min()
                f["recv_first_day_share"] = float(received[(received_time > 0) & (received_time < first + 86400)]
                                                  .sum() / total)

    # Spending: latency after the latest receive, sweeps, peel chains, fresh destinations.
    received_at = np.sort(tx_time[recv_tx][tx_time[recv_tx] > 0])
    spent_at = tx_time[spend_tx]
    if len(spend_tx):
        f["spend_sweep_frac"] = float((tx_outputs[spend_tx] == 1).mean())
        out_amount = np.expm1(values[outputs, 0])
        out_sum = np.bincount(src[outputs], weights=out_amount, minlength=n)
        out_max = np.zeros(n)
        np.maximum.at(out_max, src[outputs], out_amount)
        two = spend_tx[(tx_outputs[spend_tx] == 2) & (out_sum[spend_tx] > 0)]
        if len(two):  # peel chain: one of two outputs carries at least 90% of the value
            f["spend_peel_frac"] = float((out_max[two] / out_sum[two] >= 0.9).mean())
        in_spend = np.zeros(n, dtype=bool)
        in_spend[spend_tx] = True
        destinations = np.unique(dst[outputs & in_spend[src] & (dst != target)])
        if len(destinations):
            f["spend_to_fresh_frac"] = float((x[destinations, 2] <= FRESH_NTX).mean())
        if received_at.size:
            moments = spent_at[spent_at > 0]
            latest = np.searchsorted(received_at, moments, side="right") - 1
            latencies = (moments[latest >= 0] - received_at[latest[latest >= 0]]) / 3600
            if latencies.size:
                f["spend_latency_med_log"] = _log(float(np.median(latencies)))
                f["fast_spend_frac"] = float((latencies <= 1.0).mean())
            if (spent_at > 0).any():
                f["drain_lag_log"] = _log(max(float(spent_at.max() - received_at.max()), 0.0) / 86400)
    f["recv_spend_ratio_log"] = float(np.log((len(recv_tx) + 1) / (len(spend_tx) + 1)))

    own = np.union1d(spend_tx, recv_tx)
    own_time = tx_time[own][tx_time[own] > 0]
    if own_time.size > 1:
        hours = np.bincount(((own_time % 86400) // 3600).astype(int), minlength=24) / own_time.size
        hours = hours[hours > 0]
        f["hour_entropy"] = float(-(hours * np.log(hours)).sum() / np.log(24))
    return f


_RECORD_FEATURES = {"v1": record_features, "v2": record_features_v2, "v3": record_features_v3}
_COLUMNS = {"v1": VISIBLE, "v2": VISIBLE_V2, "v3": VISIBLE_V3}

# Chain-context feature sets: v3 plus per-graph columns that cannot be computed from the graph
# record, because they describe the target's counterparties on the whole chain (how many
# transactions each one appears in). They are read from a table built by
# data/models/v7/build_chain_features.py: ``<split root>/chain_features/<file>``, keyed by address.
# v4 counts a counterparty's transactions up to the dataset's end block; v4a estimates the
# count as of the graph's own last transaction and adds the counterparty's age then.
CHAIN_ROLES = ("sender", "receiver", "co_output")
_CHAIN_STATS = ("n", "mean_logd", "max_logd", "service_frac", "service_value", "one_shot_frac")
CHAIN_DEGREE = [f"cd_{role}_{stat}" for role in CHAIN_ROLES for stat in _CHAIN_STATS]
CHAIN_ASOF = [f"ca_{role}_{stat}" for role in CHAIN_ROLES for stat in _CHAIN_STATS + ("mean_logage",)]
CHAIN_TABLES = {"v4": ("chain_degree_v1.npz", CHAIN_DEGREE), "v4a": ("chain_asof_v1.npz", CHAIN_ASOF)}
_COLUMNS["v4"] = VISIBLE_V3 + CHAIN_DEGREE
_COLUMNS["v4a"] = VISIBLE_V3 + CHAIN_ASOF
# v5 = v4 plus what the chain passes hold beyond the transaction count: a counterparty's activity
# rate (transactions per block of its lifetime), its lifetime, and the share of its transactions
# in which it receives (1.0 = it never spent).
_CHAIN_ACTIVITY_STATS = ("mean_lograte", "max_lograte", "mean_loglife", "recv_share", "unspent_frac")
CHAIN_ACTIVITY = [f"cs_{role}_{stat}" for role in CHAIN_ROLES for stat in _CHAIN_ACTIVITY_STATS]
CHAIN_TABLES["v5"] = ("chain_degree_v2.npz", CHAIN_DEGREE + CHAIN_ACTIVITY)
_COLUMNS["v5"] = VISIBLE_V3 + CHAIN_DEGREE + CHAIN_ACTIVITY
# Exact as-of sets (paper run, plan v1.1 C4): the same columns as v4a and v5, but every counterparty
# statistic is counted by the exact block-ordered pass (data/models/paper/asof/exact_asof_pass.py) up to
# and including the block of the graph's last transaction, instead of the tip count scaled by the share of
# the counterparty's lifetime (v4a) or the tip count itself (v5). The tables live outside the split folder
# (an absolute path replaces <split root>/chain_features in chain_table_path).
EXACT_ASOF_DIR = "/mnt/mydrive/validation-model/paper_run/asof_exact"
CHAIN_TABLES["v4a_exact"] = (f"{EXACT_ASOF_DIR}/chain_asof_exact_v1.npz", CHAIN_ASOF)
_COLUMNS["v4a_exact"] = VISIBLE_V3 + CHAIN_ASOF
CHAIN_TABLES["v5a_exact"] = (f"{EXACT_ASOF_DIR}/chain_activity_exact_v1.npz", CHAIN_DEGREE + CHAIN_ACTIVITY)
_COLUMNS["v5a_exact"] = VISIBLE_V3 + CHAIN_DEGREE + CHAIN_ACTIVITY
FEATURE_SETS = FEATURE_SETS + ("v4a_exact", "v5a_exact")


def chain_table_path(base_dir, feature_set):
    """Table of a chain feature set for the split that ``base_dir`` (``<split root>/<part>``) belongs to."""
    return Path(base_dir).resolve().parent / "chain_features" / CHAIN_TABLES[feature_set][0]


def chain_rows(base_dir, feature_set, addresses):
    """``[{column: value}]`` of a chain feature set for ``addresses``; every address must be in the table."""
    path = chain_table_path(base_dir, feature_set)
    if not path.exists():
        raise FileNotFoundError(f"Feature set {feature_set} needs {path}; build it with "
                                "data/models/v7/build_chain_features.py")
    table = np.load(path, allow_pickle=False)
    columns = CHAIN_TABLES[feature_set][1]
    names = table["names"].tolist()
    if any(c not in names for c in columns):
        raise ValueError(f"{path} lacks columns {[c for c in columns if c not in names]}")
    position = {address: i for i, address in enumerate(table["addresses"].tolist())}
    missing = [a for a in addresses if a not in position]
    if missing:
        raise KeyError(f"{len(missing)} graphs (e.g. {missing[0]}) are not in {path}")
    values = table["values"][[position[a] for a in addresses]][:, [names.index(c) for c in columns]]
    return [dict(zip(columns, row)) for row in values.astype(np.float64).tolist()]


def chain_feature_tensor(base_dir, feature_set, addresses):
    """``[graphs, chain columns]`` model input, scaled like ``graph_feature_tensor`` (missing -> 0)."""
    columns = CHAIN_TABLES[feature_set][1]
    values = np.array([[row[c] for c in columns] for row in chain_rows(base_dir, feature_set, addresses)],
                      dtype=np.float64).reshape(-1, len(columns))
    values = np.nan_to_num(np.sign(values) * np.log1p(np.abs(values)), nan=0.0, posinf=0.0, neginf=0.0)
    return torch.tensor(values, dtype=torch.float)


def feature_columns(feature_set="v1"):
    return _COLUMNS[feature_set]


def _features_of_path(path, feature_set="v1"):
    return _RECORD_FEATURES[feature_set](torch.load(path, weights_only=True))


def _features_of_path_v2(path):
    return _features_of_path(path, "v2")


def feature_table(dataset, workers=8, logger=None, feature_set="v1"):
    """``[feature dict]`` for every graph of a ``CachedGraphDataset``, in dataset order (cached on disk)."""
    if feature_set in CHAIN_TABLES:
        rows = feature_table(dataset, workers, logger, "v3")
        chain = chain_rows(dataset.base_dir, feature_set, [key[0] for key in dataset.keys])
        return [{**row, **extra} for row, extra in zip(rows, chain)]
    cache = dataset.cache
    path = cache.dir / ("tabular_v1.pkl" if feature_set == "v1" else f"tabular_{feature_set}.pkl")
    compute = partial(_features_of_path, feature_set=feature_set)
    stored = {}
    if path.exists():
        with open(path, "rb") as handle:
            stored = pickle.load(handle)
    missing = [key for key in dataset.keys if key not in stored]
    if missing:
        if logger:
            logger.info("Tabular features: computing %s of %s graphs", len(missing), len(dataset.keys))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, row in zip(missing, pool.map(compute, [str(cache.path(k)) for k in missing],
                                                  chunksize=64)):
                stored[key] = row
        temporary = path.with_name(path.name + ".tmp")
        with open(temporary, "wb") as handle:
            pickle.dump(stored, handle)
        os.replace(temporary, path)
    return [stored[key] for key in dataset.keys]


def to_matrix(rows, include_time=False, feature_set="v1"):
    columns = list(_COLUMNS[feature_set])
    columns += [c for c in TIME if c not in columns] if include_time else []
    return np.array([[row.get(c, np.nan) for c in columns] for row in rows], dtype=np.float64), columns
