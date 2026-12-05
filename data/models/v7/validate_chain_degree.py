"""Data-flow checks for the v7 counterparty rows and the chain-wide degree table (read-only).

1. rows: chunk structure (offsets, roles, amounts), unique stems covering the split, target never
   among its own counterparties;
2. degree table: every counterparty is in it and was seen on chain (tx >= 1), recv <= tx,
   and a counterparty's chain transactions are at least its transactions inside any graph
   (sender and receiver transactions of one graph are disjoint, so their sum is a lower bound);
3. independent cross-check: the dataset scans counted the transactions of every target script over
   the same blocks (count_checkpoint.pkl). Targets that are also counterparties must have exactly
   the same count in the degree table;
4. span table (when present and complete): first <= last, and first == last when tx == 1.
Output: data/models/v7/validate_chain_degree.json; exit code 1 on any failed check.
"""
import glob
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "data/models/v7")
from ablation_counterparty import SPLIT, chunk_paths
from extract_counterparties import address_hash
from utils.bitcoin_codec import script_to_address

DEGREE_DIR = "/mnt/mydrive/validation-model/v7_chain_degree"
SPAN_DIR = "/mnt/mydrive/validation-model/v7_chain_span"
SCANS = "/mnt/mydrive/validation-model/v2/scan*/count_checkpoint.pkl"
END = 975359


def main():
    checks, info = {}, {}

    def check(name, ok, detail=None):
        checks[name] = bool(ok)
        if detail is not None:
            info[name] = detail
        print(("PASS" if ok else "FAIL"), name, "" if detail is None else detail, flush=True)

    targets = np.load(f"{DEGREE_DIR}/targets.npy", mmap_mode="r")
    saved = np.load(f"{DEGREE_DIR}/degree.npz")
    tx, recv = saved["tx"], saved["recv"]
    params = json.loads(str(saved["params"]))
    check("degree_pass_complete", int(saved["next_chunk"]) * params["chunk"] > params["end"] and params["end"] == END,
          {"next_chunk": int(saved["next_chunk"]), **params})
    check("targets_sorted_unique", bool((np.diff(targets[:]) > 0).all()), len(targets))
    check("every_target_seen_on_chain", int((tx == 0).sum()) == 0, {"unseen": int((tx == 0).sum())})
    check("recv_le_tx", bool((recv <= tx).all()))

    stems, rows, missing, own, bad_role, bad_amount, below, below_pair, bad_offsets = [], 0, 0, 0, 0, 0, 0, 0, 0
    for path in chunk_paths():
        z = np.load(path)
        chunk_stems = z["stems"].tolist()
        stems.extend(chunk_stems)
        offsets, h, roles, amounts, ntx = z["offsets"], z["hash"], z["role"], z["amount"], z["ntx"]
        n = len(chunk_stems)
        bad_offsets += int(offsets[0] != 0 or offsets[-1] != len(h) or (np.diff(offsets) < 0).any() or len(offsets) != n + 1)
        rows += len(h)
        gidx = np.repeat(np.arange(n), np.diff(offsets))
        k = np.minimum(np.searchsorted(targets, h), len(targets) - 1)
        missing += int((targets[k] != h).sum())
        own_hash = np.array([address_hash(s) for s in chunk_stems], dtype=np.uint64)
        own += int((h == own_hash[gidx]).sum())
        bad_role += int((roles > 3).sum())
        bad_amount += int((~(amounts >= 0)).sum())
        d = tx[k].astype(np.int64)
        below += int((d < ntx).sum())
        direct = roles <= 1  # sender and receiver transactions of one graph are disjoint
        order = np.lexsort((h[direct], gidx[direct]))
        g2, h2, n2, d2 = gidx[direct][order], h[direct][order], ntx[direct][order].astype(np.int64), d[direct][order]
        start = np.r_[True, (g2[1:] != g2[:-1]) | (h2[1:] != h2[:-1])] if len(g2) else np.zeros(0, bool)
        total = np.add.reduceat(n2, np.flatnonzero(start)) if len(g2) else np.zeros(0)
        below_pair += int((d2[start] < total).sum())
    check("chunk_offsets_consistent", bad_offsets == 0)
    check("stems_unique", len(set(stems)) == len(stems), len(stems))
    in_split = set()
    for name in ("train", "valid", "test"):
        in_split |= {p.rsplit("/", 1)[1][:-5] for p in glob.glob(f"{SPLIT}/{name}/*.gexf")}
    check("stems_equal_split_graphs", set(stems) == in_split, {"rows": len(stems), "split": len(in_split)})
    check("all_rows_in_degree_table", missing == 0, {"rows": rows, "missing": missing})
    check("target_not_its_own_counterparty", own == 0, own)
    check("roles_valid", bad_role == 0)
    check("amounts_non_negative", bad_amount == 0, bad_amount)
    check("chain_degree_ge_graph_tx_per_row", below == 0, below)
    check("chain_degree_ge_sender_plus_receiver_tx", below_pair == 0, below_pair)

    compared = equal = 0
    worst = []
    for path in sorted(glob.glob(SCANS)):
        state = pickle.load(open(path, "rb"))
        p = state["params"]
        if p["start_block"] != 0 or p["end_block"] != END or state["next_chunk"] * p["chunk_size"] <= END:
            continue
        scripts = [s for s, c in state["counts"].items() if isinstance(c, int)]
        addresses = [script_to_address(s) for s in scripts]
        keep = [i for i, a in enumerate(addresses) if a is not None]
        hashes = np.array([address_hash(addresses[i]) for i in keep], dtype=np.uint64)
        counts = np.array([state["counts"][scripts[i]] for i in keep], dtype=np.int64)
        k = np.minimum(np.searchsorted(targets, hashes), len(targets) - 1)
        hit = targets[k] == hashes
        diff = tx[k[hit]].astype(np.int64) - counts[hit]
        compared += int(hit.sum())
        equal += int((diff == 0).sum())
        worst.extend(int(v) for v in diff[diff != 0][:5])
    check("degree_equals_dataset_scan_counts", compared > 0 and equal == compared,
          {"compared": compared, "equal": equal, "example_differences": worst[:10]})

    try:
        span = np.load(f"{SPAN_DIR}/span.npz")
        sp = json.loads(str(span["params"]))
        if int(span["next_chunk"]) * sp["chunk"] > sp["end"]:
            first, last = span["first"], span["last"]
            check("span_all_seen", int((last == 0).sum() - (first == 0).sum()) <= 0 and
                  int((first == np.iinfo(np.uint32).max).sum()) == 0)
            check("span_first_le_last", bool((first <= last).all()))
            single = tx == 1
            check("span_single_tx_one_block", bool((first[single] == last[single]).all()), int(single.sum()))
            check("span_within_range", int(last.max()) <= END)
        else:
            print("SKIP span checks: pass incomplete", flush=True)
    except FileNotFoundError:
        print("SKIP span checks: no span table", flush=True)

    failed = [name for name, ok in checks.items() if not ok]
    json.dump({"checks": checks, "info": info, "failed": failed}, open("data/models/v7/validate_chain_degree.json", "w"),
              indent=2, default=str)
    print("RESULT:", "OK" if not failed else f"FAILED {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
