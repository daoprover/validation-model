"""Validate a finished ``topup-dataset`` run. Read-only: it never writes graphs.

Three layers, each a list of named checks with ``ok`` and a few examples of
what failed:

1. Accounting -- the frozen targets, the pass-1 counts and ``manifest.json``
   agree, every eligible target has exactly one graph across the output
   directories, targets without transactions or over the limit have none, and
   no ``.tmp`` files are left over.
2. Graph content -- for every written graph (or ``--graph-sample`` of them):
   the file parses, its label is the target's label and the label the source
   tables give, the target node exists, the number of transaction nodes equals
   the pass-1 count, every transaction touches the target, no transaction is
   later than the end block, and amounts are finite and non-negative.
3. Independent history -- a stratified sample is checked against electrs (a
   separate address index, not the block scanner): written graphs must hold
   exactly the confirmed transactions electrs lists up to the end block,
   "no transactions" addresses must have none, and "over the limit" ones more
   than the limit. Skipped (and reported as skipped) if electrs is down.

Usage::

    python -m index.validate_topup --hyperparams models/gnn/sage/hyperparams_topup_v4.json
"""

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

EXAMPLES = 10
WHITE = "white"


def check(name, failures, total, detail=None):
    """One named check: ``ok`` when there are no failures."""
    failures = list(failures)
    return {"name": name, "ok": not failures, "failed": len(failures), "total": total,
            "examples": failures[:EXAMPLES], **({"detail": detail} if detail is not None else {})}


def graph_path(directories, address):
    found = [os.path.join(d, f"{address}.gexf") for d in directories if os.path.exists(os.path.join(d, f"{address}.gexf"))]
    return found


def source_of(address, label, anomaly_rows, white_rows):
    """``source/category`` of a target for the breakdown."""
    if label == WHITE:
        row = white_rows.get(address)
        return f"white/{row['source']}/{row.get('white_category', '?')}" if row else "white/block_sample"
    row = anomaly_rows.get(address)
    return f"anomaly/{row['source']}/{row.get('category', '?')}" if row else "anomaly/other_table"


# --- layer 2: one graph -----------------------------------------------------

NUMERIC_TYPES = {"integer", "long", "float", "double"}


def scan_gexf(path, target):
    """Stream one GEXF file and return what layer 2 checks, in bounded memory.

    The largest top-up graphs take more than 10 GB as networkx graphs, so the file
    is read with ``iterparse`` and each node and edge is dropped once seen. Raises
    ``ValueError`` for a numeric attribute value that is not a number; float text
    in an attribute declared as an integer is accepted, as ``utils.graph.read_gexf``
    accepts it.
    """
    from xml.etree.ElementTree import iterparse

    titles = {"node": {}, "edge": {}}
    numeric = {"node": set(), "edge": set()}
    attribute_class = None
    container = None
    found = {"label": None, "has_target": False, "target_attrs": {}, "tx": {}, "touching": set(), "bad_amounts": 0}
    for event, element in iterparse(path, events=("start", "end")):
        tag = element.tag.rpartition("}")[2]
        if event == "start":
            if tag == "graph":
                found["label"] = element.get("name")
            elif tag == "attributes":
                attribute_class = element.get("class")
            elif tag in ("nodes", "edges"):
                container = element
            continue
        if tag == "attribute":
            titles.setdefault(attribute_class, {})[element.get("id")] = element.get("title")
            if element.get("type") in NUMERIC_TYPES:
                numeric.setdefault(attribute_class, set()).add(element.get("id"))
        elif tag in ("node", "edge"):
            values = {}
            for value in element.iter():
                if value.tag.rpartition("}")[2] == "attvalue":
                    key, text = value.get("for"), value.get("value")
                    if key in numeric[tag]:
                        try:
                            float(text)
                        except (TypeError, ValueError):
                            raise ValueError(f"{tag} {element.get('id') or element.get('source')}: "
                                             f"{titles[tag].get(key, key)}={text!r} is not a number") from None
                    values[titles[tag].get(key, key)] = text
            if tag == "node":
                node_id = element.get("id")
                if str(values.get("node_type", "")).strip() in ("1", "1.0"):
                    found["tx"][node_id] = float(values.get("last_transaction_time") or 0)
                if node_id == target:
                    found["has_target"], found["target_attrs"] = True, values
            else:
                amount = float(values.get("amount") or 0)
                if not math.isfinite(amount) or amount < 0:
                    found["bad_amounts"] += 1
                source, destination = element.get("source"), element.get("target")
                if destination == target:
                    found["touching"].add(source)
                elif source == target:
                    found["touching"].add(destination)
            element.clear()
            if container is not None:
                container.remove(element)
    return found


def check_graph(task):
    """Return a list of ``(check name, message)`` problems for one graph file."""
    path, address, label, expected_count, max_time = task
    problems = []
    target = f"address:{address}"
    try:
        found = scan_gexf(path, target)
    except Exception as exc:  # noqa: BLE001 - any parse error is a finding
        return [("parses", f"{address}: {type(exc).__name__}: {exc}")], None
    if found["label"] != label:
        problems.append(("graph_label", f"{address}: graph says {found['label']!r}, target {label!r}"))
    if not found["has_target"]:
        return problems + [("target_node", f"{address}: no node {target}")], None
    tx_nodes = found["tx"]
    if len(tx_nodes) != expected_count:
        problems.append(("tx_count", f"{address}: {len(tx_nodes)} transaction nodes, pass 1 counted {expected_count}"))
    target_attr = found["target_attrs"].get("num_transactions")
    if target_attr is not None and int(round(float(target_attr))) != expected_count:
        problems.append(("target_num_transactions", f"{address}: node says {target_attr}, pass 1 counted {expected_count}"))
    detached = [n for n in tx_nodes if n not in found["touching"]]
    if detached:
        problems.append(("tx_touch_target", f"{address}: {len(detached)} transactions do not touch the target, e.g. {detached[0]}"))
    if max_time is not None and tx_nodes and max(tx_nodes.values()) > max_time:
        problems.append(("time_after_end_block",
                         f"{address}: transaction time {max(tx_nodes.values()):.0f} > end block time {max_time:.0f}"))
    if found["bad_amounts"]:
        problems.append(("amounts", f"{address}: {found['bad_amounts']} edges with a negative or non-finite amount"))
    txids = sorted({n.split(":")[1] for n in tx_nodes})
    return problems, txids


# --- layer 3: electrs -------------------------------------------------------

def electrs_history(client, script_hex, end_block):
    """Sorted confirmed txids up to ``end_block``, or ``None`` if electrs refused (e.g. history too large)."""
    from utils.node_client import NodeError, script_hash

    try:
        history = client.call("blockchain.scripthash.get_history", script_hash(script_hex))
    except (NodeError, OSError, ValueError) as exc:
        return None, str(exc)
    return sorted({item["tx_hash"] for item in history if 0 < item["height"] <= end_block}), None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hyperparams", default="models/gnn/sage/hyperparams_topup_v4.json")
    parser.add_argument("--graph-sample", type=int, default=0, help="check only this many graphs in layer 2 (0 = all)")
    parser.add_argument("--electrs-written", type=int, default=200)
    parser.add_argument("--electrs-no-tx", type=int, default=100)
    parser.add_argument("--electrs-over", type=int, default=50)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-electrs", action="store_true")
    parser.add_argument("--skip-graphs", action="store_true", help="skip layer 2 (e.g. to re-run only the electrs check)")
    parser.add_argument("--out", default=None, help="report path (default: data/models/v4/validate_<topup dir>_<time>.json)")
    args = parser.parse_args(argv)

    from index.block_scan import read_labeled_addresses
    from utils.label_sources import read_extra_labels

    started = time.time()
    config = json.loads(Path(args.hyperparams).read_text())
    dataset, scan, node = config["dataset"], config["dataset"]["scan"], config["dataset"]["node"]
    topup_dir = Path(scan["topup_checkpoint_dir"])
    directories = [dataset["raw_dataset"], *scan.get("extra_output_dirs", [])]
    limit = dataset.get("max_transactions_per_address")
    out = Path(args.out or f"data/models/v4/validate_{topup_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    if out.exists():
        raise FileExistsError(out)
    report = {"hyperparams": args.hyperparams, "topup_dir": str(topup_dir), "directories": directories, "layers": {}}

    def log(message):
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    # --- layer 1 ------------------------------------------------------------
    log("layer 1: accounting")
    saved = json.loads((topup_dir / "targets.json").read_text())
    end_block = saved["end_block"]
    targets = {bytes.fromhex(s): (address, label) for s, address, label in saved["targets"]}
    with open(topup_dir / "count_checkpoint.pkl", "rb") as handle:
        counted = pickle.load(handle)
    counts = counted["counts"]
    params = counted["params"]
    chunks = math.ceil((params["end_block"] - params["start_block"] + 1) / params["chunk_size"])
    manifest_path = topup_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None

    no_tx = [s for s in targets if not counts.get(s)]
    over = [s for s in targets if limit is not None and counts.get(s, 0) > limit]
    eligible = [s for s in targets if counts.get(s) and (limit is None or counts[s] <= limit)]
    layer1 = [
        check("targets_unique", [f"{len(saved['targets']) - len(targets)} duplicate scripts"] if len(targets) != len(saved["targets"]) else [],
              len(saved["targets"])),
        check("targets_unique_addresses", [f"{len(targets) - len({a for a, _ in targets.values()})} duplicate addresses"]
              if len({a for a, _ in targets.values()}) != len(targets) else [], len(targets)),
        check("count_pass_complete", [] if counted["next_chunk"] == chunks else [f"next_chunk {counted['next_chunk']} of {chunks}"], chunks),
        check("count_pass_end_block", [] if params["end_block"] == end_block else [f"count pass {params['end_block']} vs targets {end_block}"], 1),
        check("counts_only_targets", [s.hex() for s in counts if s not in targets], len(counts)),
        check("groups_add_up", [] if len(no_tx) + len(over) + len(eligible) == len(targets)
              else [f"{len(no_tx)} + {len(over)} + {len(eligible)} != {len(targets)}"], len(targets),
              {"targets": len(targets), "eligible": len(eligible), "over_limit": len(over), "no_transactions": len(no_tx)}),
    ]
    if manifest is None:
        layer1.append(check("manifest_exists", ["manifest.json missing: the run has not finished"], 1))
    else:
        graphs = manifest["graphs"]
        layer1 += [
            check("manifest_no_transactions", [] if graphs["no_transactions"] == len(no_tx)
                  else [f"manifest {graphs['no_transactions']} vs recount {len(no_tx)}"], 1),
            check("manifest_over_limit", [] if graphs["over_limit"] == len(over) == manifest["addresses_over_limit"]
                  else [f"manifest {graphs['over_limit']}/{manifest['addresses_over_limit']} vs recount {len(over)}"], 1),
            check("manifest_written_plus_existing", [] if graphs["written"] + graphs["existing"] == len(eligible)
                  else [f"written {graphs['written']} + existing {graphs['existing']} != eligible {len(eligible)}"], 1,
                  graphs),
        ]
    placed, missing, duplicated = {}, [], []
    for s in eligible:
        address = targets[s][0]
        found = graph_path(directories, address)
        if not found:
            missing.append(address)
        elif len(found) > 1:
            duplicated.append(f"{address}: {found}")
        if found:
            placed[s] = found[0]
    stray = [f"{targets[s][0]}: {p}" for s in (*no_tx, *over) for p in graph_path(directories, targets[s][0])]
    tmp_left = [str(p) for d in directories for p in Path(d).glob("*.gexf.tmp")]
    layer1 += [
        check("every_eligible_has_graph", missing, len(eligible)),
        check("no_graph_in_two_directories", duplicated, len(eligible)),
        check("no_graph_without_transactions_or_over_limit", stray, len(no_tx) + len(over)),
        check("no_tmp_files_left", tmp_left, len(directories)),
    ]
    report["layers"]["1_accounting"] = layer1
    log(f"layer 1: {sum(c['ok'] for c in layer1)}/{len(layer1)} checks ok")

    # Label tables, for the label check and the breakdown.
    log("loading label tables")
    heist = read_labeled_addresses(dataset["raw_dataset_csv"], include_white=False, logger=None)
    extra = read_extra_labels(dataset.get("extra_labels", []))
    expected = dict(extra)
    expected.update(heist)
    anomaly_rows, white_rows = {}, {}
    for spec in dataset.get("extra_labels", []):
        if spec.get("format") == "labels_json":
            for row in json.loads(Path(spec["path"]).read_text())["labels"]:
                anomaly_rows.setdefault(row["address"], row)
    for spec in dataset.get("extra_white_labels", []) or []:
        for row in json.loads(Path(spec["path"]).read_text())["labels"]:
            white_rows.setdefault(row["address"], row)
    wrong_label = []
    for s, (address, label) in targets.items():
        want = expected.get(address, WHITE)
        if label != want:
            wrong_label.append(f"{address}: target {label!r}, tables {want!r}")
    both = sorted(set(white_rows) & set(expected))
    report["layers"]["1_accounting"] += [
        check("target_label_matches_tables", wrong_label, len(targets)),
        check("no_address_both_white_and_anomaly", both, len(white_rows)),
    ]

    # Breakdown of what the run produced, by source and by label.
    groups = {"written": [s for s in eligible if s in placed], "no_transactions": no_tx, "over_limit": over}
    report["breakdown_by_source"] = {
        name: dict(Counter(source_of(*targets[s], anomaly_rows, white_rows) for s in members).most_common())
        for name, members in groups.items()}
    report["breakdown_by_label"] = {
        name: dict(Counter(targets[s][1] for s in members).most_common(60)) for name, members in groups.items()}

    # --- layer 2 ------------------------------------------------------------
    rng = random.Random(args.seed)
    to_check = sorted(placed, key=lambda s: targets[s][0])
    if args.skip_graphs:
        to_check = []
    elif args.graph_sample and args.graph_sample < len(to_check):
        to_check = rng.sample(to_check, args.graph_sample)
    max_time = None
    try:
        import urllib.request

        base = node["bitcoind_url"].rstrip("/")
        with urllib.request.urlopen(f"{base}/rest/blockhashbyheight/{end_block}.json", timeout=30) as response:
            block_hash = json.loads(response.read())["blockhash"]
        with urllib.request.urlopen(f"{base}/rest/headers/1/{block_hash}.json", timeout=30) as response:
            header = json.loads(response.read())[0]
        # Block times may run up to two hours ahead of median time.
        max_time = float(header["time"]) + 7200
    except Exception as exc:  # noqa: BLE001
        log(f"layer 2: no end block time from bitcoind REST ({exc}); time check skipped")
    log(f"layer 2: checking {len(to_check)} graphs with {args.workers} workers")
    tasks = [(placed[s], targets[s][0], targets[s][1], counts[s], max_time) for s in to_check]
    problems, txids = Counter(), {}
    examples = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (task, (found, ids)) in enumerate(zip(tasks, pool.map(check_graph, tasks, chunksize=16)), 1):
            for name, message in found:
                problems[name] += 1
                examples.setdefault(name, []).append(message)
            if ids is not None:
                txids[task[1]] = ids
            if done % 5000 == 0:
                log(f"layer 2: {done}/{len(tasks)} graphs, problems {dict(problems)}")
    names = ["parses", "graph_label", "target_node", "tx_count", "target_num_transactions",
             "tx_touch_target", "time_after_end_block", "amounts"]
    if args.skip_graphs:
        report["layers"]["2_graph_content"] = [{"name": "graph_content", "ok": None, "skipped": "--skip-graphs"}]
    else:
        report["layers"]["2_graph_content"] = [
            {**check(name, examples.get(name, []), len(tasks)), "failed": problems.get(name, 0)}
            for name in names if not (name == "time_after_end_block" and max_time is None)]
        if max_time is None:
            report["layers"]["2_graph_content"].append(
                {"name": "time_after_end_block", "ok": None, "skipped": "bitcoind REST unreachable"})
    log(f"layer 2: problems {dict(problems) or 'none'}")

    # --- layer 3 ------------------------------------------------------------
    layer3 = []
    if args.skip_electrs:
        layer3.append({"name": "electrs", "ok": None, "skipped": "--skip-electrs"})
    else:
        from utils.node_client import ElectrsClient

        host, _, port = node.get("electrs_address", "127.0.0.1:50001").rpartition(":")
        try:
            client = ElectrsClient(host or "127.0.0.1", int(port), node.get("timeout", 120))
            tip = client.call("blockchain.headers.subscribe")["height"]
        except Exception as exc:  # noqa: BLE001
            client, tip = None, None
            layer3.append({"name": "electrs", "ok": None, "skipped": f"electrs unreachable: {exc}"})
        if client is not None and tip < end_block:
            layer3.append({"name": "electrs", "ok": None, "skipped": f"electrs at {tip}, behind end block {end_block}"})
            client = None
        if client is not None:
            def stratified(members, n):
                by_label = {}
                for s in members:
                    by_label.setdefault(targets[s][1] == WHITE, []).append(s)
                picked = []
                for group in by_label.values():
                    share = max(1, round(n * len(group) / max(len(members), 1)))
                    picked += rng.sample(group, min(share, len(group)))
                return picked

            sample_written = [s for s in stratified(groups["written"], args.electrs_written)]
            mismatch, refused = [], []
            for s in sample_written:
                address = targets[s][0]
                ids, error = electrs_history(client, s.hex(), end_block)
                if ids is None:
                    refused.append(f"{address}: {error}")
                    continue
                graph_ids = txids.get(address)
                if graph_ids is None:
                    graph_ids = (check_graph((placed[s], address, targets[s][1], counts[s], None))[1]) or []
                if ids != graph_ids:
                    extra_in_graph = len(set(graph_ids) - set(ids))
                    missing_in_graph = len(set(ids) - set(graph_ids))
                    mismatch.append(f"{address}: electrs {len(ids)}, graph {len(graph_ids)} "
                                    f"(missing {missing_in_graph}, extra {extra_in_graph})")
            layer3.append(check("written_graph_equals_electrs_history", mismatch + refused, len(sample_written)))

            sample_no_tx = stratified(no_tx, args.electrs_no_tx)
            funded = []
            for s in sample_no_tx:
                ids, error = electrs_history(client, s.hex(), end_block)
                if ids is None or ids:
                    funded.append(f"{targets[s][0]}: {error or f'{len(ids)} transactions'}")
            layer3.append(check("no_transactions_really_empty", funded, len(sample_no_tx)))

            sample_over = stratified(over, args.electrs_over)
            small = []
            for s in sample_over:
                ids, error = electrs_history(client, s.hex(), end_block)
                # electrs refusing a huge history also means "over the limit".
                if ids is not None and len(ids) <= limit:
                    small.append(f"{targets[s][0]}: electrs {len(ids)}, pass 1 {counts[s]}")
            layer3.append(check("over_limit_really_over", small, len(sample_over)))
            report["electrs_tip"] = tip
    report["layers"]["3_electrs"] = layer3

    checks = [c for layer in report["layers"].values() for c in layer]
    report["summary"] = {"passed": sum(c.get("ok") is True for c in checks),
                         "failed": [c["name"] for c in checks if c.get("ok") is False],
                         "skipped": [c["name"] for c in checks if c.get("ok") is None],
                         "seconds": round(time.time() - started)}
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    for layer, items in report["layers"].items():
        for c in items:
            status = {True: "PASS", False: "FAIL", None: "SKIP"}[c.get("ok")]
            extra_text = f" {c['failed']}/{c['total']}" if c.get("ok") is False else c.get("skipped", "")
            print(f"{status}  {layer:16s} {c['name']}{extra_text and ' ' + str(extra_text)}")
    print(json.dumps(report["summary"]), f"\nreport: {out}", flush=True)
    return 0 if not report["summary"]["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
