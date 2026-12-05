# DAOprover Bitcoin Graph Classifier

This project builds graph neural-network classifiers over Bitcoin address and
transaction activity. The current supervised task maps each graph to either
`white` or `anomaly`.

## Scope and safety boundary

This model is an anomaly detector, **not a Bitcoin consensus validator**. Its
prediction must never replace validation performed by Bitcoin Core. It does not
verify UTXOs, scripts, signatures, amounts, locktimes, sequence rules, witnesses,
or double-spend rules.

## Data sources

Every source of labels or blockchain data used by the project. Downloaded
files live under `data/external/` (not committed); the download date is in the
file name or noted below. Cite these in any publication.

### Anomaly (ransomware) labels

| Source | What it provides | License / terms | Used as | Where |
| --- | --- | --- | --- | --- |
| **BitcoinHeist** (UCI ML Repository; Akcora, Li, Gel, Kantarcioglu, *BitcoinHeist: Topological Data Analysis for Ransomware Detection on the Bitcoin Blockchain*, IJCAI-PRICAI 2020) | ~2.9 M addresses 2009–2018; the ransomware rows (about 20.8k addresses) combine three earlier label sets, listed in the next three rows | CC BY 4.0 | anomaly labels (`dataset.raw_dataset_csv`); its `white` rows are not used | `data/BitcoinHeistData.csv` |
| ↳ *princeton* labels (Huang et al., *Tracking Ransomware End-to-end*, IEEE S&P 2018) | Cerber and Locky addresses, 2016–2017 | via BitcoinHeist | label prefix `princeton` | |
| ↳ *montreal* labels (Paquet-Clouston, Haslhofer, Dupont, *Ransomware payments in the Bitcoin ecosystem*, J. Cybersecurity 2019) | 35 families (CryptoLocker, CryptXXX, DMALocker, SamSam, …), up to 2017 | via BitcoinHeist | label prefix `montreal` | |
| ↳ *padua* labels (Conti, Gangwal, Ruj, *On the economic significance of ransomware campaigns: A Bitcoin transactions perspective*, Computers & Security 2018) | CryptoWall, Jigsaw, KeRanger, … | via BitcoinHeist | label prefix `padua` | |
| **Ransomwhere** (Cable, ransomwhe.re, 2022–) | crowd-sourced, reviewed ransomware payment addresses with family names; Bitcoin entries used (11,178 addresses; 2,933 never received a transaction) | CC BY 4.0 | anomaly labels (`dataset.extra_labels`, prefix `ransomwhere`) | `data/external/ransomwhere/ransomwhere.json` |
| **Conti payments** (Gray, Cable, Brown, Cuiujuclu, McCoy, *Money Over Morals: A Business Analysis of Conti Ransomware*, eCrime 2023; github.com/cablej/conti-payments) | 75 likely Conti ransom-payment addresses (`expanded_conti_addresses.csv`) and 666 addresses from the leaked chats labelled salary / reimbursement / victim (`labeled_addresses.csv`) | CC BY 4.0 | `ransom_payment` addresses as anomalies; operator and victim wallets kept for reference only | `data/external/conti/` (downloaded 2026-11-13) |
| **OFAC SDN list** (US Treasury, Office of Foreign Assets Control, `SDN.CSV`) | "Digital Currency Address - XBT" entries; only the entities designated for ransomware are used (SamSam: Khorashadizadeh, Ghorbaniyan; REvil: Polyanin, Vasinskyi; IRGC-linked ransomware actors: Khatibi Aghada, Nikaeen Ravari; LockBit: Sungatov, Kondratiev, Khoroshev — see `OFAC_RANSOMWARE` in `index/external_labels.py`) | US government work, public domain | `ransomware_actor` (wallets of designated actors, not necessarily ransom wallets) | `data/external/ofac/sdn_2026-11-13.csv` |

### Other illicit categories (dataset v2)

| Source | What it provides | License / terms | Used as | Where |
| --- | --- | --- | --- | --- |
| **Real-CATS** (github.com/sjdseu/Real-CATS; *Real-CATS: A Practical Training Ground for Real-Time Cryptocurrency Address Classification*, built from Chainabuse reports up to 2024-05-30) | `CB.tsv`: 90,597 user-reported criminal Bitcoin addresses with about 70 report tags (40,032 with at least one transaction) | MIT | anomaly labels, prefix `realcats`, one family per report tag and grouped into categories: `scam`, `extortion` (blackmail, sextortion), `illicit_service` (tumblers, darknet markets), `theft` (hack, theft, malware, clipper), `terrorism`, `ransomware_reported`. Tags Other, Exchange, wallets, Cash App, Gambling and Child Abuse are dropped, as are addresses without transactions or with more than 1,000 | `data/external/realcats/` (downloaded 2026-11-13) |
| **GraphSense TagPacks** (github.com/graphsense/graphsense-tagpacks, GraphSense core team) | `aft-alqaeda-forfeit_vc.yaml` (155 addresses from the US DOJ al-Qaeda forfeiture complaint), `hydra.yaml` (Hydra market, OFAC), `blender_io.yaml` (Blender.io mixer, OFAC), `mixing_fc2021.yaml` (mixers, FC 2021 paper), `binance_hack.yaml` (Binance 2019 hack), `ponzi_scheme.yaml`, `ofac.yaml` | MIT | anomaly labels, prefix `graphsense`, categories `terrorism`, `illicit_service`, `theft`, `scam`, `sanctions`. `hacks.yaml` was downloaded but not used: its entries are mostly victim exchange wallets | `data/external/graphsense/` (downloaded 2026-11-13) |
| **OFAC SDN list, all other entities** (`SDN.CSV` plus `SDN_COMMENTS.CSV`, which holds the remarks `SDN.CSV` truncates) | XBT addresses of the non-ransomware designations (laundering services, markets, DPRK, drug and terrorism cases) | public domain | category `sanctions`, prefix `sanction` | `data/external/ofac/` |

Not used: the CISA #StopRansomware advisories (the site blocks automated downloads, and 98 of their 101 addresses are already in Ransomwhere), the 2025 LockBit panel leak (stolen data; only 19 of about 60k addresses were ever funded), BABD-13 (CC BY-NC-ND, 22 GB), Elliptic++ (no family labels), WalletExplorer itself (its cluster tags enter through the GraphSense `walletexplorer.yaml` pack, see label tables v3).

`python cli.py build-label-table` merges Conti (ransom payments), OFAC, GraphSense
and Real-CATS into `data/external/extra_labels_v2.json`: one entry per new
address with `label` (source prefix + family), `category`, source and details.
Addresses already labelled by BitcoinHeist or Ransomwhere, or already sampled
as white, are left out. `python cli.py export-label-transactions` writes
`data/external/extra_labels_v2_transactions.json` after the scan: every
address with its transactions (txid, time, amount received and sent, fee).

`python cli.py collect-external-labels` combines the Conti and OFAC addresses
into `data/external/extra_ransomware_addresses.json`: one entry per address with
family, `category` (`ransom_payment`, `ransomware_actor`, `operator_*`,
`victim`), source, whether BitcoinHeist or Ransomwhere already label it, and its
transactions up to the dataset end block.

### Label tables v3: hard anomalies and hard whites (downloaded 2026-11-15)

Out-of-fold scores on the v3 train split showed where the model struggles: white
graphs from 2020 on score as anomalies two to three times as often as older ones,
and the missed anomalies are mostly 2018+ scams (blackmail, investment, darknet,
theft). These sources add anomalies of those kinds and whites that look like
services rather than random users.

| Source | What it provides | License / terms | Used as | Where |
| --- | --- | --- | --- | --- |
| **WatchYourBack tag database** (Gomez, Moreno-Sanchez, Caballero et al., *Watch Your Back: Identifying Cybercrime Financial Relationships in Bitcoin through Back-and-Forth Exploration*, ACM CCS 2022, and the CCS 2023 revenue-estimation paper; github.com/cybersec-code/watchyourback, `data/tagging/`) | BitcoinAbuse reports to 2021-02 (blackmail, sextortion, ransomware, tumbler, darknet; "other" dropped), Deadbolt ransom notes, clipper malware (Avast Clipsa IOCs and others), malware, terrorism; exchange, gambling, service, donation and Lightning channel-opening tags | GPL-3.0 | anomalies with prefix `wyb` (family names shared with Real-CATS: `BlackmailScam`, `SextortionScam`, …); exchange/service/gambling/donation/Lightning tags as whites. `usgov`, `onlinewallet`, `username` and hacked-service tags are dropped | `data/external/watchyourback_2026-11-15/` |
| **GraphSense TagPacks**, further packs (MIT) | anomalies: `sextortion_talos`, `sextortion_excello`, `ransomware` (Paquet-Clouston et al.), `lazarus`, `lazarus2`, `plustoken`, `electrum_phishing`, `twitter_hack_scam`, `africrypt-hack`, `sinbad_io`, WalletExplorer `market` / `mixing_service` clusters. Whites: `exchange-wallets-*` (published reserve wallets), `miners`, `miners_additional`, `service-wallets-checksig`, WalletExplorer exchange / service / pool / gambling clusters (names suggesting crime, markets or mixers excluded). `samourai.yaml` (CoinJoin users) is used for neither | MIT | prefix `graphsense` (anomalies), whites | `data/external/graphsense_2026-11-15/` |
| **Real-CATS** `BB.tsv` (same project as `CB.tsv`) | 86,583 benign Bitcoin addresses of exchange customers up to 2024-05, the counterpart of the Chainabuse scam reports | MIT | whites (`exchange_customer`), with 1 to 1,000 transactions | `data/external/realcats_benign/` |

`python cli.py build-label-tables-v3` writes `data/external/extra_labels_v3.json`
(anomalies) and `data/external/hard_whites_v3.json` (whites, label `white` plus
`white_category` and `entity`). Addresses already labelled, already sampled as
white or already with a graph are skipped, as are addresses that one source calls
an anomaly and another a white. Whites are capped at 3,000 per service entity
(BitMEX alone publishes 336k reserve addresses; Lightning has 233k channel
addresses), seeded. A config's `dataset.extra_white_labels`
(`[{"path": "./data/external/hard_whites_v3.json"}]`) makes `topup-dataset` scan
these whites too; `models/gnn/sage/hyperparams_topup_v4.json` is that top-up (new
checkpoint directory `data/assets/v2/scan_topup3`, same end block 975359).

### White (normal) addresses and blockchain data

| Source | What it provides | Used for |
| --- | --- | --- |
| Own **Bitcoin Core** node (REST and RPC, local) | full blocks up to the dataset end block | the block scan that builds every graph and samples white addresses from random transactions (`index/block_scan.py`) |
| Own **electrs** index (local) | address histories | earlier indexing path (`index/`) |
| **mempool.space** and **blockstream.info** public Esplora APIs | address transaction histories | white addresses of the 2019–2024 sample (`index/provider_whites.py`) and the transactions of the Conti/OFAC addresses; requests are rate-limited, and the address list is sent to these services |

## Graph representation

Each transaction is represented explicitly:

```text
input address -> transaction -> output address
```

This preserves repeated transactions and avoids inventing an input-to-output
mapping that does not exist in Bitcoin. Node features are always ordered as:

1. `total_sent`
2. `total_received`
3. `num_transactions`
4. `total_fees`
5. `avg_transaction_value`

Edge features are always ordered as `amount`, `fee`, `size`, and `timestamp`.
Missing values are zero-filled; random fallback features are not used. Count and
value features receive a deterministic `log1p` scale before entering the model.

The model never sees absolute time. The `timestamp` edge feature is
`log1p(seconds since the graph's first transaction)`. Anomaly graphs (2013–2018)
and white graphs come from different periods, so an absolute timestamp would let
the model separate the classes by year instead of by behavior, and would put any
newer address outside the training range. Relative time keeps the behavioral
signal: activity span, gaps between transactions, and how fast funds move on.
The feature is computed at load time, so this change alone does not require
reindexing.

## Setup

Python 3.10 or later is required.

```bash
cd /path/to/daoprover/validation-model
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run every command below from the `validation-model` directory. Paths in
`models/gnn/gat/hyperparams.json` are resolved relative to the current working
directory.

## Preprocessing

Preprocessing has two stages:

1. fetch address histories and build labeled GEXF graphs in
   `data/assets/v2/graphs`;
2. split those graphs into leakage-safe train, validation, and test directories.

The generated graph data is intentionally not committed to Git.

### 1. Configure preprocessing

Edit the `dataset` section of `models/gnn/gat/hyperparams.json`:

```json
{
  "dataset": {
    "raw_dataset": "./data/assets/v2/graphs",
    "raw_dataset_csv": "./data/BitcoinHeistData.csv",
    "train": "./data/assets/v2/train",
    "valid": "./data/assets/v2/valid",
    "test": "./data/assets/v2/test",
    "start_block": 215000,
    "end_block": 215070,
    "step": 7,
    "txs_per_block": 2,
    "max_transactions_per_address": 1000,
    "seed": 42
  }
}
```

`start_block` is inclusive and `end_block` is exclusive. The indexer visits
blocks using `range(start_block, end_block, step)` and samples at most
`txs_per_block` addresses at random (seeded by `seed` and the block height) from
each block. Coinbase transactions are skipped so mining-pool payout addresses do
not enter the white class, and every anomaly address in `raw_dataset_csv` is
excluded. Addresses with more than `max_transactions_per_address` transactions
(exchanges, pools) are skipped rather than truncated.

Start with the small range above. The repository's configured range,
`215000..556000` with `step: 7`, covers January 2013 to December 2018, the same
years as the BitcoinHeist anomaly labels, so white and anomaly graphs come from
the same period. It attempts roughly 97,000 address downloads and may take
several days. The indexer waits four seconds between addresses and between
history pages.

#### Fastest: build everything with one block scan

```bash
python cli.py build-dataset --verbose 1
```

This replaces both indexing commands below when a local, non-pruned Bitcoin
Core node with `rest=1` is available (Bitcoin Core 30+ for
`/rest/spenttxouts`). It does not need electrs or `txindex`:

1. samples the white addresses exactly like `index-white-addresses`;
2. streams every block from `0` to `dataset.scan.end_block` (default: the tip)
   through bitcoind REST with `dataset.scan.workers` processes, keeping the
   transactions that touch any anomaly or white address;
3. counts each address's transactions first, then collects only addresses with
   at most `dataset.max_transactions_per_address` transactions into compressed
   shards in the checkpoint directory;
4. writes one graph per address to `raw_dataset`, skipping files that already
   exist. Each file is written to `<address>.gexf.tmp` and renamed when
   complete, so an interrupted run never leaves a truncated graph.

Graphs whose compressed records exceed 4 MB are written last, smallest first,
by a memory-aware scheduler: it measures the peak RAM of each graph and starts
another only when the estimates of all running ones fit in free memory, so the
largest graphs (tens of GB of RAM) run alone.

To write to two disks at once, list more directories in
`dataset.scan.extra_output_dirs` (for example an SSD next to an HDD
`raw_dataset`). Small graphs alternate between `raw_dataset` and every extra
directory whose disk still has more than `dataset.scan.extra_reserve_gb` free;
large graphs go to `raw_dataset`. An address is never written to two
directories.

Per-address lookups cost thousands of random disk reads on an HDD-backed node
(minutes per address through electrs); the scan reads the chain in order
instead. Graphs are identical to the ones built from blockchain.info.

Progress is checkpointed in `dataset.scan.checkpoint_dir` every ten minutes;
rerunning the command resumes. Pin `--end-block` to the block of the first run
when resuming later, or the new tip changes the settings and the checkpoint is
refused. The sampled white addresses
(`white_addresses.json`) and a `manifest.json` with the scanned range, tip hash
and counts are kept there too.

#### Data source

`dataset.source` selects where transactions come from:

- `"local"`: a local Bitcoin Core node plus an
  [electrs](https://github.com/romanz/electrs) server. electrs finds the
  transactions of each address; bitcoind returns them with fees and spent
  outputs (`getrawtransaction` verbosity 2 with the block hash, so `txindex` is
  not required, but the node must not be pruned). There is no rate limit, so
  addresses are processed by `node.workers` threads in parallel with no sleep.
  The produced graphs are identical to the blockchain.info ones.
- `"blockchain_info"`: the public API. One address every four seconds.

Override per run with `--source local|blockchain_info` and `--workers N`.

Settings for the local source live in `dataset.node`:

```json
"node": {
  "bitcoind_url": "http://127.0.0.1:8332",
  "electrs_address": "127.0.0.1:50001",
  "bitcoin_conf": "/path/to/bitcoin.conf",
  "workers": 8,
  "rpc_batch_size": 200,
  "timeout": 120
}
```

RPC credentials are never stored in this file. They are read from the
`BITCOIND_RPC_USER`/`BITCOIND_RPC_PASSWORD` environment variables, from
`rpcuser`/`rpcpassword` in `bitcoin_conf`, or from the `.cookie` in `datadir`.

electrs answers requests on one thread, so a single huge address (an exchange
with millions of transactions) blocks every worker. Set `index_lookup_limit`
in the electrs config (for example `index_lookup_limit = 2000`) so those
lookups fail fast; such addresses are skipped anyway by
`max_transactions_per_address`.

Lookup failures are logged and the affected address is skipped. If 200
addresses in a row fail, indexing stops, because the backend is most likely
down.

### 2. Index labeled anomaly addresses

Place the labeled CSV at the configured `raw_dataset_csv` path. The preferred
format is:

```csv
address,label
1ExampleAddress,ransomware
1AnotherAddress,white
```

If the first row contains columns named `address` and `label`, their order does
not matter. Otherwise the file is read as headerless BitcoinHeistData: column 0
is the address, column 9 the label, and the first row is data. BitcoinHeist has
one row per address per day, so addresses are deduplicated (20,849 unique
anomaly addresses).

Run:

```bash
python cli.py index-marked-addresses --verbose 1
```

Only non-`white` rows are indexed by default. Pass `--include-white` to also
index the CSV's `white` rows; for BitcoinHeist that is about 2.6 million
addresses and would take months at the default rate.

The original label is stored in each GEXF file. During binary training, every
label other than the exact string `white` is mapped to `anomaly`.

### 3. Index normal addresses from Bitcoin blocks

Run:

```bash
python cli.py index-white-addresses --verbose 1
```

These graphs are saved with the `white` label. If an address already exists and
a later labeled CSV assigns it an anomaly label, rerunning
`index-marked-addresses` updates the stored label without downloading the graph
again.

You may run either indexing command first. To train a binary classifier, the
final dataset must contain both `white` and non-`white` graphs.

### 4. Inspect the raw graph output

```bash
find data/assets/v2/graphs -type f -name '*.gexf' | wc -l
python - <<'PY'
from collections import Counter
from pathlib import Path
import networkx as nx

counts = Counter()
for path in Path("data/assets/v2/graphs").glob("*.gexf"):
    graph = nx.read_gexf(path)
    label = graph.graph.get("name")
    counts["white" if label == "white" else "anomaly"] += 1
print(dict(counts))
PY
```

Do not continue until both classes have usable samples. A heavily imbalanced
dataset is supported through class-weighted loss, but it still needs enough
independent anomaly groups for validation and testing.

### 5. Create train, validation, and test splits

The splitter copies files by default, preserving the raw graph directory:


```bash
python dataset/split.py data/assets/v2/graphs data/assets/v2 --seed 42
```

With graphs on two disks, pass both directories. `--link` hard-links files that
are on the destination's disk instead of copying them (instant, no extra
space; files on another disk are copied), and `--workers` reads graphs in
parallel:

```bash
python dataset/split.py data/assets/v2/graphs data/assets/v2_ssd/graphs data/assets/v2 --seed 42 --link --workers 8
```

The split order is by file name, so it does not depend on which disk a graph
is on. Existing files in the destination are never overwritten.

Expected output resembles:

```text
train=700 valid=150 test=150
```

The exact counts can differ because graphs sharing any transaction are kept in
the same partition. This prevents transaction leakage between train,
validation, and test data. Legacy address-to-address graphs without explicit
`transaction:*` nodes are rejected and must be regenerated with the current
indexer.

**Balanced split (v3).** Graphs that share transactions are often addresses
of one wallet or service, and the large ones are tightly linked: in v2 the
median graph of 1 MB and more shared 29% of its transactions with other
graphs. A split that keeps every such group whole (`--strategy community`)
pushes nearly all large graphs into train: v2 had a median graph of 85 KB in
train but 11-13 KB in validation and test. `--strategy balanced` fixes that:

1. Louvain communities of transaction-sharing graphs are split again until
   none has more than `--max-group` graphs (default 100).
2. Communities go to the split that is least filled relative to its target,
   averaged over their families and file-size buckets, so all splits get the
   same mix of families and of small and large graphs.
3. Validation and test never share a transaction; the graphs that would are
   moved to train.
4. Train graphs keep everything except the transactions they share with
   validation/test. The removed transaction keys go to `prune.pkl`, which the
   dataset config names as `dataset.prune_transactions`; the graph cache then
   builds pruned records (new keys, the originals stay). A graph with nothing
   left goes to `excluded/`. `split_report.json` summarizes sizes and families.

```bash
python dataset/split.py data/assets/v2/split_v2/train data/assets/v2/split_v2/valid data/assets/v2/split_v2/test \
  data/assets/v2/split_v3 --seed 42 --link --workers 4 --strategy balanced \
  --cache-index /media/sempai/data/validation-model/v2/cache/v1_fanout100_seed42/index.pkl
```

`--cache-index` takes labels and 64-bit transaction keys from the graph cache
instead of re-reading the GEXF files. On v2 the result is 188,191 / 35,163 /
34,523 graphs (146 excluded), median graph 47 / 26 / 25 KB, and Locky at
7% / 10% of its graphs in validation / test (it was almost absent from v2 test).

**Audit.** `python cli.py audit-split --hyperparams <config>` checks that
validation and test are safe to use (`evaluation/audit.py`): no address and no
transaction in two splits (after pruning), and how much evaluation graphs are
exposed to training (their address as a node in a training graph, shared
counterparties, identical feature vectors), plus label, family and size balance.
It exits with code 2 when a hard check fails.

Use `--move` only if you intentionally want to remove files from the raw graph
directory:

```bash
python dataset/split.py data/assets/v2/graphs data/assets/v2 --seed 42 --move
```

### 6. Verify the prepared directory layout

```text
data/
├── BitcoinHeistData.csv
└── assets/
    ├── graphs/       # raw generated graphs
    ├── train/        # training graphs
    ├── valid/        # checkpoint-selection graphs
    └── test/         # final evaluation graphs
```

Check the split counts:

```bash
for split in train valid test; do
  printf '%s: ' "$split"
  find "data/assets/v2/$split" -type f -name '*.gexf' | wc -l
done
```

If preprocessing is rerun with a different seed or source dataset, empty the
old split directories first or write to a new destination. The splitter does
not delete stale files already present in the destination.

## Training and evaluation

After preprocessing succeeds:

```bash
python cli.py build-cache   # optional: training builds missing records itself
python cli.py train-gat
python cli.py tune-threshold   # needed when testing.anomaly_threshold is "auto"
python cli.py test-gat
```

**Graph cache.** GEXF is parsed once into compact tensor records
(`dataset/graph_cache.py`, under `dataset.cache_dir`). Records are keyed by
file name, size and mtime, so hard-linked or `copy2`-copied split directories
share one cache, and a second run rebuilds nothing. Records match the networkx
loader feature for feature (`tests/test_graph_cache.py`). With
`dataset.max_tx_fanout` set, a transaction node keeps at most that many address
neighbours (seeded sample, labeled address always kept). That bounds the few
graphs with exchange-sized transactions; node features still describe the full
transaction. Graph options applied at load time:

- `dataset.edge_time_feature`: `time_of_day` (the paper's label), `relative` or `both`.
- `dataset.node_features`: `base` (5 aggregates) or `typed` (adds is-transaction and
  is-labeled-address flags).
- `dataset.edge_direction`: `forward` or `both` (adds reverse edges with a direction flag).

**Model.** A `model` section selects the configurable `GraphGAT`: input
projection, `num_layers` residual GAT blocks with edge features, and a readout
concatenating `mean`/`max` pooling and the labeled address embedding
(`target`). Without a `model` section the original two-layer `GraphGATConv`
is used.

**Training.**
- Batches hold at most `training.batch_size` graphs and
  `training.max_nodes_per_batch` nodes.
- The optimizer is AdamW with `weight_decay`. ReduceLROnPlateau
  (`lr_scheduler`) and early stopping (`early_stopping_patience`) both follow
  `training.monitor`, for example `val_average_precision`.
- An out-of-memory batch is skipped and counted, not fatal.

Every run writes to `<training.checkpoint_dir>/<meta.version>/`:

| File | Content |
| --- | --- |
| `best.pt` | weights saved by the best-weights hook whenever the monitored validation metric improves (`torch.load(..., weights_only=True)`) |
| `best.json` | epoch and all metrics of the best epoch |
| `last.pt` | full state after each epoch (model, optimizer, scheduler, RNG, history) |
| `history.jsonl` | one line of metrics per epoch |
| `run.json` | hyperparameters and split sizes |
| `final.pt` | last weights |

With `training.resume` set (the default), an interrupted run continues from
`last.pt`. An existing run directory is never overwritten: change
`meta.version` for a new run. Point `testing.model_path` at `best.pt`.

Without a `dataset.valid` directory, training holds out a grouped validation
subset of the training graphs instead. Graphs connected by any shared
transaction stay in the same split, and training fails if a leakage-free
validation set cannot be formed. The test directory stays separate, and
evaluation rejects shared transactions between train and test.

Evaluation treats `anomaly` as the positive class and reports accuracy, balanced
accuracy, anomaly precision/recall/F1, ROC AUC, average precision, and a confusion
matrix. Interactive plots are disabled by default and can be enabled with
`testing.show_plots`. Each `test-gat` result is appended to `test.jsonl` next to
the weights.

**Decision threshold.** Training uses a class-weighted loss, so the argmax
decision (anomaly when P(anomaly) > 0.5) favours recall over precision.
`python cli.py tune-threshold` scores the validation set with
`testing.model_path` and picks the P(anomaly) threshold with the highest anomaly
F1 (never using the test set). It appends the choice, with the argmax numbers
for comparison, to `threshold.jsonl` next to the weights. `testing.anomaly_threshold`
is `null` (argmax), a number, or `"auto"` (the last tuning for `model_path`).
AP and ROC AUC do not depend on the threshold.

With `testing.threshold_criterion: "f0.5"` the threshold maximizes F0.5
instead, which weighs precision twice as much as recall (fewer false alarms).

**Models v2 (dataset v3).** `models/*/hyperparams_v3.json`:
- `model.graph_features: true` adds the graph's 34 tabular features
  (`models/tabular/features.py`, signed log1p) to the readout through a small
  projection, so the GNN head also sees the totals, degrees and timing the
  tabular baseline uses.
- `model.architecture: "graph_gine"` (GINEConv): edge features (amount, fee,
  size, time) enter every message, and sum aggregation keeps neighbour counts.
- Checkpoints are chosen by `val_average_precision`, without family balancing,
  and the threshold by F0.5.
- `python cli.py ensemble --config models/ensemble/ensemble_v3.json` stacks the
  models (`evaluation/ensemble.py`): a logistic regression on their validation
  logits, with the threshold from 5-fold cross-validated validation scores. The
  test set is scored once. Each member's scores are cached as
  `scores_<split>.npz` next to its weights.

Checkpoints produced by the old random-feature/address-to-address pipeline are
not compatible with this corrected representation and must be retrained.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover deterministic feature extraction, transaction accounting,
preservation of repeated relationships, labels, and GEXF round trips.
