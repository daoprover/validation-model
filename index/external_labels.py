"""Extra ransomware labels from public sources, with each address's transactions.

Sources (downloaded into ``data/external/``):

- **Conti** (Gray, Cable, Brown, Cuiujuclu, McCoy 2023, "Money Over Morals",
  CC BY 4.0; github.com/cablej/conti-payments):
  ``expanded_conti_addresses.csv`` (75 likely ransom-payment addresses) and
  ``labeled_addresses.csv`` (666 addresses from the leaked chats, labeled
  salary / reimbursement / ransom).
- **OFAC SDN list** (US Treasury, public domain): Bitcoin addresses
  ("Digital Currency Address - XBT") of the entities in ``OFAC_RANSOMWARE``,
  those designated for ransomware according to the OFAC press releases. All
  other entities (exchanges, mixers, markets, DPRK, drugs) are left out.

Every address gets a ``category``: ``ransom_payment`` (receives ransom),
``ransomware_actor`` (wallet of a designated ransomware actor) or
``operator_<kind>`` (salary / reimbursement wallets of the group) or
``victim`` (a paying victim); the last two are not ransom wallets and are kept
for reference only. Only ``ANOMALY_CATEGORIES`` are meant
as anomaly labels.

Transactions come from Esplora providers (``index/provider_whites.py``), cut at
``end_block``. Fetches are cached in ``<output>.fetch.jsonl``, so an
interrupted run continues where it stopped.
"""

import csv
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from index.provider_whites import PAGE_SIZE, EsploraClient

ANOMALY_CATEGORIES = ("ransom_payment", "ransomware_actor")

# OFAC SDN entity number -> (family, note). Attribution from the OFAC/Treasury press releases.
OFAC_RANSOMWARE = {
    "26137": ("SamSam", "Khorashadizadeh, SamSam ransomware (OFAC, 2018-11-28)"),
    "26138": ("SamSam", "Ghorbaniyan, SamSam ransomware (OFAC, 2018-11-28)"),
    "33858": ("REvilSodinokibi", "Polyanin, Sodinokibi/REvil ransomware (OFAC, 2021-11-08)"),
    "33859": ("REvilSodinokibi", "Vasinskyi, Sodinokibi/REvil ransomware, Kaseya attack (OFAC, 2021-11-08)"),
    "38419": ("IranIRGCRansomware", "Khatibi Aghada, IRGC-affiliated ransomware actors (OFAC, 2022-09-14)"),
    "38420": ("IranIRGCRansomware", "Nikaeen Ravari, IRGC-affiliated ransomware actors (OFAC, 2022-09-14)"),
    "47680": ("LockBit", "Sungatov, LockBit affiliate (OFAC, 2024-02-20)"),
    "47682": ("LockBit", "Kondratiev, LockBit affiliate (OFAC, 2024-02-20)"),
    "48603": ("LockBit", "Khoroshev, LockBit leader (OFAC, 2024-05-07)"),
}


def read_conti(directory):
    """``[(address, family, category, source, detail)]`` from the Conti repository files."""
    directory = Path(directory)
    rows = {}
    with open(directory / "expanded_conti_addresses.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            address = row["address"].strip()
            rows[address] = (address, "Conti", "ransom_payment", "conti_payments",
                             "expanded_conti_addresses.csv (likely ransom payment)")
    with open(directory / "labeled_addresses.csv", newline="") as handle:
        for row in csv.DictReader(handle, skipinitialspace=True):
            address, kind = row["address"].strip(), row["label"].strip()
            if address in rows:
                continue
            if kind == "ransom":
                category = "ransom_payment"
            elif kind == "victim":
                category = "victim"  # a paying victim's address: not an anomaly
            else:
                category = "operator_" + re.sub(r"\W+", "_", kind)
            rows[address] = (address, "Conti", category, "conti_payments", f"labeled_addresses.csv ({kind})")
    return list(rows.values())


def read_ofac(sdn_csv):
    """``[(address, family, category, source, detail)]`` for the ransomware entities of ``OFAC_RANSOMWARE``."""
    rows = []
    with open(sdn_csv, encoding="latin-1", newline="") as handle:
        for record in csv.reader(handle):
            if len(record) < 12 or record[0] not in OFAC_RANSOMWARE:
                continue
            family, note = OFAC_RANSOMWARE[record[0]]
            for address in re.findall(r"Digital Currency Address - XBT ([0-9A-Za-z]+)", record[11]):
                rows.append((address, family, "ransomware_actor", "ofac_sdn", f"{record[1]}; {note}"))
    return rows


def fetch_history(client, address, end_height, max_transactions, max_pages=200):
    """Confirmed Esplora transactions of ``address`` up to ``end_height`` (newest first) or a reason."""
    stats = client.get(f"/address/{address}")
    total = stats["chain_stats"]["tx_count"]
    kept, after_end, last, pages = [], 0, None, 0
    while total:
        page = client.get(f"/address/{address}/txs/chain" + (f"/{last}" if last else ""))
        pages += 1
        for tx in page:
            if tx["status"]["block_height"] > end_height:
                after_end += 1
            else:
                kept.append(tx)
        if (kept or len(page) < PAGE_SIZE) and max_transactions is not None and total - after_end > max_transactions:
            return None, "over_limit", total - after_end
        if len(page) < PAGE_SIZE:
            break
        if pages >= max_pages:
            return None, "too_many_pages", total - after_end
        last = page[-1]["txid"]
    return kept, None, len(kept)


def summarize(address, tx):
    """One transaction as seen from ``address``: amounts it received and sent (satoshi)."""
    received = sum(v["value"] for v in tx["vout"] if v.get("scriptpubkey_address") == address)
    sent = sum(v["prevout"]["value"] for v in tx["vin"]
               if v.get("prevout") and v["prevout"].get("scriptpubkey_address") == address)
    return {"txid": tx["txid"], "block_height": tx["status"]["block_height"],
            "time": tx["status"]["block_time"], "received_sat": received, "sent_sat": sent,
            "fee_sat": tx.get("fee", 0)}


def collect_external_labels(conti_dir, ofac_csv, output, providers, end_block, max_transactions, logger,
                            requests_per_second=0.5, known_labels=None):
    """Write ``output`` (JSON list, one entry per address with its transactions); returns the summary."""
    output = Path(output)
    entries = {}
    for row in read_conti(conti_dir) + read_ofac(ofac_csv):
        entries.setdefault(row[0], row)  # Conti first: its labels are the more specific ones
    logger.info("External labels: %s addresses (%s Conti, %s OFAC ransomware entities)", len(entries),
                sum(1 for r in entries.values() if r[3] == "conti_payments"),
                sum(1 for r in entries.values() if r[3] == "ofac_sdn"))

    fetch_path = output.with_name(output.name + ".fetch.jsonl")
    fetched = {}
    if fetch_path.exists():
        for line in fetch_path.read_text().splitlines():
            record = json.loads(line)
            fetched[record["address"]] = record
    pending = [address for address in sorted(entries) if address not in fetched]
    clients = [EsploraClient(url, requests_per_second) for url in providers]
    lock = threading.Lock()

    def work(item):
        index, address = item
        client = clients[index % len(clients)]
        try:
            transactions, reason, count = fetch_history(client, address, end_block, max_transactions)
            record = {"address": address, "status": reason or "ok", "tx_count": count,
                      "transactions": [summarize(address, tx) for tx in transactions or []],
                      "raw": transactions or [], "provider": client.base_url}
        except Exception as exc:  # noqa: BLE001 - recorded, retried on the next run
            record = {"address": address, "status": "failed", "error": repr(exc)[:200]}
        with lock:
            if record["status"] != "failed":
                with open(fetch_path, "a") as handle:
                    handle.write(json.dumps(record) + "\n")
            fetched[address] = record
            done = sum(1 for a in entries if a in fetched)
            if done % 50 == 0 or done == len(entries):
                logger.info("external labels: %s/%s fetched", done, len(entries))

    with ThreadPoolExecutor(max_workers=2 * len(clients)) as pool:
        list(pool.map(work, enumerate(pending)))

    known_labels = known_labels or {}
    result = []
    for address in sorted(entries):
        _, family, category, source, detail = entries[address]
        record = fetched.get(address, {"status": "failed"})
        result.append({
            "address": address, "blockchain": "bitcoin", "family": family, "category": category,
            "anomaly": category in ANOMALY_CATEGORIES, "source": source, "source_detail": detail,
            "already_labeled_as": known_labels.get(address),
            "status": record["status"], "tx_count": record.get("tx_count"),
            "transactions": record.get("transactions", []),
        })
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps({
        "end_block": end_block, "max_transactions": max_transactions,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sources": {
            "conti_payments": "Gray et al. 2023, Money Over Morals (CC BY 4.0), github.com/cablej/conti-payments",
            "ofac_sdn": f"US Treasury OFAC SDN list ({Path(ofac_csv).name}), public domain",
        },
        "anomaly_categories": list(ANOMALY_CATEGORIES),
        "addresses": result,
    }, indent=1))
    temporary.replace(output)
    summary = {}
    for entry in result:
        key = (entry["source"], entry["category"], entry["status"])
        summary[key] = summary.get(key, 0) + 1
    return {" / ".join(k): v for k, v in sorted(summary.items())}


def raw_transactions(output):
    """``{address: [esplora tx]}`` from the fetch cache, for building graphs."""
    fetch_path = Path(output).with_name(Path(output).name + ".fetch.jsonl")
    records = [json.loads(line) for line in fetch_path.read_text().splitlines()]
    return {r["address"]: r.get("raw", []) for r in records if r["status"] == "ok"}


# --------------------------------------------------------------------------------------------
# Combined label table for the next dataset version (all sources; see README "Data sources").

BTC_ADDRESS = re.compile(r"^(?:[13][1-9A-HJ-NP-Za-km-z]{25,34}|bc1[02-9ac-hj-np-z]{11,87})$")

# Real-CATS (Chainabuse user reports) tags -> category; tags not listed are dropped
# (Other, Exchange, Online/Electrum Wallet, Cash App, Gambling, Child Abuse and Exploitation).
REALCATS_CATEGORIES = {
    "ransomware_reported": ["Ransomware", "Ransom"],
    "extortion": ["Blackmail Scam", "Sextortion Scam", "Extortion"],
    "theft": ["Hack", "Theft", "Malware", "Clipper", "Wallet Drainer", "Data Breach Exploitation",
              "Bruteforce Attack", "Man in the Middle Attack", "SIM Swap Scam", "Contract Exploit Scam", "DDoS Attack"],
    "illicit_service": ["Bitcoin Tumbler", "Darknet Market", "Money laundering", "Drug Trafficking"],
    "terrorism": ["Terrorism"],
}
REALCATS_DROPPED = {"Other", "Exchange", "Online Wallet", "Electrum Wallet", "Cash App", "Cash app", "Gambling",
                    "Child Abuse and Exploitation"}

# GraphSense TagPacks (MIT) used, with family and category.
GRAPHSENSE_PACKS = {
    "aft-alqaeda-forfeit_vc.yaml": ("AlQaedaForfeiture", "terrorism"),
    "hydra.yaml": ("HydraMarket", "illicit_service"),
    "blender_io.yaml": ("BlenderIO", "illicit_service"),
    "mixing_fc2021.yaml": ("MixingFC2021", "illicit_service"),
    "binance_hack.yaml": ("BinanceHack2019", "theft"),
    "ponzi_scheme.yaml": ("PonziScheme", "scam"),
    "ofac.yaml": ("OFAC", "sanctions"),
}


def _tag(text):
    return re.sub(r"[^0-9A-Za-z]+", "", text.title() if text.islower() else text) or "Unknown"


def realcats_category(tag):
    if tag in REALCATS_DROPPED:
        return None
    for category, tags in REALCATS_CATEGORIES.items():
        if tag in tags:
            return category
    return "scam" if re.search(r"scam|scheme|fraud|phish|fake|social ?engineer|pump", tag, re.I) else None


def read_realcats(path, max_transactions):
    """Real-CATS ``CB.tsv`` rows with at least one and at most ``max_transactions`` transactions."""
    csv.field_size_limit(1 << 30)
    rows = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            category = realcats_category(row["label"].strip())
            try:
                count = int(float(row["transaction_number"] or 0))
            except ValueError:
                count = 0
            if category is None or count < 1 or (max_transactions and count > max_transactions):
                continue
            rows.append({"address": row["address"].strip(), "source": "realcats", "family": _tag(row["label"].strip()),
                         "category": category, "detail": f"Real-CATS CB.tsv: {row['label'].strip()}",
                         "first_seen": row["first_time"], "reported_tx": count})
    return rows


def read_graphsense(directory):
    rows = []
    for name, (family, category) in GRAPHSENSE_PACKS.items():
        path = Path(directory) / name
        if not path.exists():
            continue
        for address in re.findall(r"address: (\S+)", path.read_text()):
            if BTC_ADDRESS.match(address):
                rows.append({"address": address, "source": "graphsense", "family": family, "category": category,
                             "detail": f"GraphSense TagPack {name}"})
    return rows


def read_ofac_full(sdn_csv, comments_csv):
    """All OFAC XBT addresses (remarks completed from ``SDN_COMMENTS.CSV``), ransomware entities marked."""
    remarks = {}
    with open(sdn_csv, encoding="latin-1", newline="") as handle:
        for record in csv.reader(handle):
            if len(record) >= 12:
                remarks[record[0]] = [record[1], record[11]]
    if comments_csv and Path(comments_csv).exists():
        with open(comments_csv, encoding="latin-1", newline="") as handle:
            for record in csv.reader(handle):
                if len(record) >= 2 and record[0] in remarks:
                    remarks[record[0]][1] += record[1]
    rows = []
    for number, (name, text) in remarks.items():
        for address in re.findall(r"Digital Currency Address - XBT ([0-9A-Za-z]+)", text):
            if number in OFAC_RANSOMWARE:
                family, note = OFAC_RANSOMWARE[number]
                rows.append({"address": address, "source": "ofac", "family": family, "category": "ransomware",
                             "detail": f"{name}; {note}"})
            else:
                rows.append({"address": address, "source": "sanction", "family": _tag(name.split(",")[0]),
                             "category": "sanctions", "detail": f"OFAC SDN: {name}"})
    return rows


def build_label_table(sources, known_labels, white_addresses, output, logger, max_transactions=1000):
    """One deduplicated table of new labels; existing labels and white samples always win.

    ``sources``: dict with ``conti_dir``, ``ofac_csv``, ``ofac_comments``, ``graphsense_dir``,
    ``realcats_tsv``. Order of priority among new sources: Conti ransom payments, OFAC
    ransomware actors, GraphSense (government/forensic), other OFAC entries, Real-CATS.
    Each entry gets ``label`` = source prefix + family (e.g. ``realcatsSextortionScam``),
    the form ``evaluation/families.py`` reads.
    """
    conti = [{"address": a, "source": "conti", "family": f, "category": "ransomware", "detail": d}
             for a, f, c, _, d in read_conti(sources["conti_dir"]) if c == "ransom_payment"]
    ofac = read_ofac_full(sources["ofac_csv"], sources.get("ofac_comments"))
    ordered = (conti + [r for r in ofac if r["source"] == "ofac"] + read_graphsense(sources["graphsense_dir"])
               + [r for r in ofac if r["source"] == "sanction"]
               + read_realcats(sources["realcats_tsv"], max_transactions))
    table, skipped = {}, {"invalid": 0, "already_labeled": 0, "white_sample": 0, "duplicate": 0}
    for row in ordered:
        address = row["address"]
        if not BTC_ADDRESS.match(address):
            skipped["invalid"] += 1
        elif address in known_labels:
            skipped["already_labeled"] += 1
        elif address in white_addresses:
            skipped["white_sample"] += 1  # already a white graph: never relabelled
        elif address in table:
            skipped["duplicate"] += 1
        else:
            table[address] = {**row, "label": row["source"] + row["family"]}
    counts = {}
    for row in table.values():
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    temporary = Path(str(output) + ".tmp")
    temporary.write_text(json.dumps({"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "skipped": skipped,
                                     "categories": counts, "labels": list(table.values())}, indent=1))
    temporary.replace(output)
    logger.info("Label table %s: %s new addresses %s; skipped %s", output, len(table), counts, skipped)
    return counts, skipped


def export_label_transactions(table_path, graph_dirs, output, logger):
    """JSON of every label-table address with its transactions, read from the built graphs.

    For each address: label fields plus ``status`` (``ok`` or ``no_graph``: no transactions,
    over the transaction limit or not scanned) and ``transactions``: ``txid``, ``time``,
    ``received_sat`` and ``sent_sat`` (amounts of this address in that transaction) and
    ``fee_sat`` (the transaction's fee).
    """
    from dataset.graph_cache import parse_gexf

    rows = json.loads(Path(table_path).read_text())["labels"]
    entries, counts = [], {"ok": 0, "no_graph": 0}
    for number, row in enumerate(rows, 1):
        address = row["address"]
        path = next((Path(d) / f"{address}.gexf" for d in graph_dirs if (Path(d) / f"{address}.gexf").exists()), None)
        transactions = {}
        if path is not None:
            _, node_ids, _, edges = parse_gexf(str(path))
            target = f"address:{address}"
            for source, destination, values in edges:
                a, b = node_ids[source], node_ids[destination]
                if target not in (a, b):
                    continue
                tx = b if a == target else a
                entry = transactions.setdefault(tx.split(":", 1)[1], {
                    "time": int(float(values.get("timestamp", 0) or 0)), "received_sat": 0, "sent_sat": 0,
                    "fee_sat": int(float(values.get("fee", 0) or 0))})
                amount = int(float(values.get("amount", 0) or 0))
                entry["sent_sat" if a == target else "received_sat"] += amount
        status = "ok" if path is not None else "no_graph"
        counts[status] += 1
        entries.append({**row, "status": status, "tx_count": len(transactions),
                        "transactions": [{"txid": txid, **values} for txid, values in
                                         sorted(transactions.items(), key=lambda item: item[1]["time"])]})
        if number % 5000 == 0:
            logger.info("export: %s/%s addresses", number, len(rows))
    temporary = Path(str(output) + ".tmp")
    temporary.write_text(json.dumps({"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "label_table": str(table_path),
                                     "counts": counts, "addresses": entries}))
    temporary.replace(output)
    logger.info("Exported %s: %s", output, counts)
    return counts


# --- Label tables v3: hard anomalies and hard (service / exchange-customer) whites --------------------------
#
# Sources (README "Data sources", downloaded 2026-11-15):
#   WatchYourBack tag database (Gomez et al., CCS'22/'23; GPL-3.0): data/tagging/*.tags CSV rows
#     ``address,currency,category,actor,detail,url``.
#   GraphSense TagPacks (MIT): the packs in GRAPHSENSE_V3_ANOMALY / GRAPHSENSE_V3_WHITE.
#   Real-CATS BB.tsv (MIT): benign exchange-customer addresses (whites).
# Family names reuse the Real-CATS tags where they mean the same thing (``BlackmailScam``,
# ``SextortionScam``, ``BitcoinTumbler``, ...), so one family spans sources.

WYB_BITCOINABUSE = {
    "blackmail-scam": ("BlackmailScam", "extortion"), "sextortion": ("SextortionScam", "extortion"),
    "ransomware": ("Ransomware", "ransomware_reported"), "bitcoin-tumbler": ("BitcoinTumbler", "illicit_service"),
    "darknet-market": ("DarknetMarket", "illicit_service"),
}  # bitcoinabuse_other is dropped
WYB_ANOMALY_CATEGORIES = {
    "sextortion": ("SextortionScam", "extortion"), "clipper": ("Clipper", "theft"), "malware": ("Malware", "theft"),
    "bankingtrojan": ("Malware", "theft"), "theft": ("Theft", "theft"), "mixer": ("BitcoinTumbler", "illicit_service"),
    "drugtrafficking": ("DrugTrafficking", "illicit_service"), "terrorism": ("Terrorism", "terrorism"),
    "scam": ("PhishingScam", "scam"),
}
# WatchYourBack categories used as whites -> white category; usgov, onlinewallet, username and
# miscabuse without a bitcoinabuse report are ambiguous and dropped.
WYB_WHITE_CATEGORIES = {"exchange": "exchange", "gambling": "gambling", "service": "service",
                        "payment-processor": "service", "lightningnetwork": "lightning", "donation": "donation"}

GRAPHSENSE_V3_ANOMALY = {
    "sextortion_talos.yaml": ("SextortionScam", "extortion"), "sextortion_excello.yaml": ("SextortionScam", "extortion"),
    "ransomware.yaml": (None, "ransomware"),  # family = the tag's label (Paquet-Clouston et al. families)
    "lazarus.yaml": ("Lazarus", "theft"), "lazarus2.yaml": ("Lazarus", "theft"),
    "plustoken.yaml": ("PlusTokenScam", "scam"), "electrum_phishing.yaml": ("PhishingScam", "scam"),
    "twitter_hack_scam.yaml": ("TwitterHackScam", "scam"), "africrypt-hack.yaml": ("AfricryptScam", "scam"),
    "sinbad_io.yaml": ("BitcoinTumbler", "illicit_service"),
}  # samourai.yaml (CoinJoin users) is neither white nor anomaly and is not used
GRAPHSENSE_V3_WHITE = ("exchange-wallets-", "miners", "service-wallets-checksig", "walletexplorer")
WALLETEXPLORER_ANOMALY = {"market": ("DarknetMarket", "illicit_service"),
                          "mixing_service": ("BitcoinTumbler", "illicit_service")}
WALLETEXPLORER_WHITE = {"exchange", "service", "miner", "wallet_service", "gambling"}
# WalletExplorer "service" clusters that are criminal or seized services: never whites.
DUBIOUS_SERVICE = re.compile(r"crime|silk|agora|evolution|hydra|market|mix|laundr|dark|bitbond|ponzi|scam|hack", re.I)
# Families that only GraphSense v3 introduces (category lookup for evaluation/families.py).
GRAPHSENSE_V3_FAMILIES = {family: category for family, category in GRAPHSENSE_V3_ANOMALY.values() if family}


def read_tagpack(path):
    """``(header, tags)`` of a GraphSense TagPack (flat YAML subset; no PyYAML needed)."""
    header, tags, in_tags = {}, [], False
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not in_tags:
            if line.startswith("tags:"):
                in_tags = True
            elif ":" in line and not line.startswith(" "):
                key, value = line.split(":", 1)
                header[key.strip()] = value.strip().strip("'\"")
            continue
        match = re.match(r"^(\s*)(-\s+)?([A-Za-z_]+):\s*(.*)$", line)
        if not match:
            continue
        if match.group(2):
            tags.append({})
        if tags:
            tags[-1][match.group(3)] = match.group(4).strip().strip("'\"")
    return header, [{**header, **tag} for tag in tags]


def read_watchyourback(directory):
    """``(anomalies, whites)`` rows from the WatchYourBack ``*.tags`` files under ``directory``."""
    anomalies, whites = [], []
    for path in sorted(Path(directory).rglob("*.tags")):
        with open(path, newline="", encoding="utf-8", errors="replace") as handle:
            for record in csv.reader(handle):
                if len(record) < 5 or record[1].strip().lower() != "btc":
                    continue
                address, category, actor, detail = (field.strip() for field in record[0:1] + record[2:5])
                base = {"address": address, "source": "wyb",
                        "detail": f"WatchYourBack {path.name}: {category}/{actor}/{detail}"}
                if category == "miscabuse" and detail.startswith("bitcoinabuse_"):
                    mapped = WYB_BITCOINABUSE.get(detail[len("bitcoinabuse_"):])
                elif category == "miscabuse" and actor == "electrumattackers":
                    mapped = ("PhishingScam", "scam")
                elif category in ("ransomware", "serverransomware"):
                    mapped = (_tag(actor) if actor else "Ransomware", "ransomware")
                else:
                    mapped = WYB_ANOMALY_CATEGORIES.get(category)
                if mapped:
                    anomalies.append({**base, "family": mapped[0], "category": mapped[1]})
                elif category in WYB_WHITE_CATEGORIES and "hack" not in detail:
                    whites.append({**base, "white_category": WYB_WHITE_CATEGORIES[category],
                                   "entity": actor or category})
    return anomalies, whites


def read_graphsense_v3(directory):
    """``(anomalies, whites)`` rows from the GraphSense packs of label table v3."""
    anomalies, whites = [], []
    for path in sorted(Path(directory).glob("*.yaml")):
        name = path.name
        if name not in GRAPHSENSE_V3_ANOMALY and not name.startswith(GRAPHSENSE_V3_WHITE):
            continue
        _, tags = read_tagpack(path)
        for tag in tags:
            address = tag.get("address", "")
            if tag.get("currency", "BTC").upper() != "BTC" or not BTC_ADDRESS.match(address):
                continue
            base = {"address": address, "source": "graphsense", "detail": f"GraphSense TagPack {name}"}
            entity = tag.get("actor") or tag.get("label") or ""
            if name in GRAPHSENSE_V3_ANOMALY:
                family, category = GRAPHSENSE_V3_ANOMALY[name]
                if not family:  # ransomware.yaml: the tag's family; "unknown ransomware" -> Ransomware
                    family = _tag(tag.get("label", ""))
                    family = "Ransomware" if family.lower().startswith("unknown") else family
                anomalies.append({**base, "family": family, "category": category})
                continue
            category = tag.get("category", "")
            if name == "walletexplorer.yaml" and category in WALLETEXPLORER_ANOMALY:
                family, category = WALLETEXPLORER_ANOMALY[category]
                anomalies.append({**base, "family": family, "category": category,
                                  "detail": base["detail"] + f": {tag.get('label', '')}"})
            elif (name != "walletexplorer.yaml" or category in WALLETEXPLORER_WHITE) \
                    and not DUBIOUS_SERVICE.search(tag.get("label", "") + " " + entity):
                whites.append({**base, "white_category": category or "service", "entity": entity})
    return anomalies, whites


def read_realcats_benign(path, max_transactions):
    """Real-CATS ``BB.tsv``: benign exchange-customer addresses with 1..``max_transactions`` transactions."""
    csv.field_size_limit(1 << 30)
    rows = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            try:
                count = int(float(row["transaction_number"] or 0))
            except ValueError:
                count = 0
            if count < 1 or (max_transactions and count > max_transactions):
                continue
            rows.append({"address": row["address"].strip(), "source": "realcats", "white_category": "exchange_customer",
                         "entity": "exchange customer", "detail": "Real-CATS BB.tsv", "first_seen": row["first_time"],
                         "reported_tx": count})
    return rows


def build_label_tables_v3(sources, known_labels, white_addresses, anomaly_output, white_output, logger,
                          max_transactions=1000, white_caps=None, entity_cap=None, seed=42):
    """New anomaly labels and new labelled whites, deduplicated against everything already in the dataset.

    ``sources``: ``watchyourback_dir``, ``graphsense_dir``, ``realcats_benign_tsv``.
    ``known_labels``: every anomaly address already labelled; ``white_addresses``: every white
    already sampled. An address named as an anomaly by one new source and as a white by another
    is ambiguous and used for neither. ``white_caps``: ``{white_category: n}`` random subsample
    (seeded), e.g. Lightning channel addresses, of which there are 230k. ``entity_cap``: at most
    that many whites per service entity (BitMEX alone publishes 330k reserve addresses);
    Real-CATS exchange customers are separate users and not capped.
    Anomaly entries get ``label`` = prefix + family (``wybSextortionScam``); white entries
    ``label`` = ``white`` plus ``white_category`` and ``entity``.
    """
    import random

    wyb_anomalies, wyb_whites = read_watchyourback(sources["watchyourback_dir"])
    gs_anomalies, gs_whites = read_graphsense_v3(sources["graphsense_dir"])
    benign = read_realcats_benign(sources["realcats_benign_tsv"], max_transactions)
    new_anomalies = gs_anomalies + wyb_anomalies  # forensic packs first
    new_whites = gs_whites + benign + wyb_whites
    anomaly_named = {row["address"] for row in new_anomalies}
    white_named = {row["address"] for row in new_whites}
    ambiguous = anomaly_named & white_named

    def dedupe(rows, kind):
        table, skipped = {}, {"invalid": 0, "already_labeled": 0, "white_sample": 0, "duplicate": 0, "ambiguous": 0}
        for row in rows:
            address = row["address"]
            if not BTC_ADDRESS.match(address):
                skipped["invalid"] += 1
            elif address in ambiguous:
                skipped["ambiguous"] += 1
            elif address in known_labels:
                skipped["already_labeled"] += 1
            elif address in white_addresses:
                skipped["white_sample"] += 1
            elif address in table:
                skipped["duplicate"] += 1
            else:
                label = "white" if kind == "white" else row["source"] + row["family"]
                table[address] = {**row, "label": label}
        return table, skipped

    anomalies, anomaly_skipped = dedupe(new_anomalies, "anomaly")
    whites, white_skipped = dedupe(new_whites, "white")
    capped = {}
    rng = random.Random(seed)
    for category, cap in (white_caps or {}).items():
        members = sorted(address for address, row in whites.items() if row["white_category"] == category)
        if len(members) > cap:
            dropped = set(members) - set(rng.sample(members, cap))
            for address in dropped:
                del whites[address]
            capped[category] = {"available": len(members), "kept": cap}

    if entity_cap:
        by_entity = {}
        for address, row in whites.items():
            if row["white_category"] != "exchange_customer":
                by_entity.setdefault((row["white_category"], row["entity"].lower()), []).append(address)
        for (category, entity), members in sorted(by_entity.items()):
            if len(members) > entity_cap:
                members = sorted(members)
                for address in set(members) - set(rng.sample(members, entity_cap)):
                    del whites[address]
                capped[f"{category}:{entity}"] = {"available": len(members), "kept": entity_cap}

    def count(table, key):
        counts = {}
        for row in table.values():
            counts[row[key]] = counts.get(row[key], 0) + 1
        return dict(sorted(counts.items(), key=lambda item: -item[1]))

    created = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    for output, table, skipped, key, extra in (
            (anomaly_output, anomalies, anomaly_skipped, "category", {}),
            (white_output, whites, white_skipped, "white_category", {"capped": capped})):
        temporary = Path(str(output) + ".tmp")
        temporary.write_text(json.dumps({"created": created, "sources": sources, "skipped": skipped, **extra,
                                         "categories": count(table, key), "labels": list(table.values())}, indent=1))
        temporary.replace(output)
        logger.info("Label table %s: %s addresses %s; skipped %s %s", output, len(table), count(table, key),
                    skipped, extra or "")
    return anomalies, whites
