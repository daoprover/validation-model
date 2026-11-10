# DAOprover Bitcoin Graph Classifier

This project builds graph neural-network classifiers over Bitcoin address and
transaction activity. The current supervised task maps each graph to either
`white` or `anomaly`.

## Scope and safety boundary

This model is an anomaly detector, **not a Bitcoin consensus validator**. Its
prediction must never replace validation performed by Bitcoin Core. It does not
verify UTXOs, scripts, signatures, amounts, locktimes, sequence rules, witnesses,
or double-spend rules.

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
3. writes one graph per address to `raw_dataset`, skipping files that already
   exist.

Per-address lookups cost thousands of random disk reads on an HDD-backed node
(minutes per address through electrs); the scan reads the chain in order
instead. Graphs are identical to the ones built from blockchain.info.

Progress is checkpointed in `dataset.scan.checkpoint_dir` every ten minutes;
rerunning the command resumes. The sampled white addresses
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

Expected output resembles:

```text
train=700 valid=150 test=150
```

The exact counts can differ because graphs sharing any transaction are kept in
the same partition. This prevents transaction leakage between train,
validation, and test data. Legacy address-to-address graphs without explicit
`transaction:*` nodes are rejected and must be regenerated with the current
indexer.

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
python cli.py train-gat
python cli.py test-gat
```

Training uses a fixed seed, class-weighted loss, and a held-out validation
subset. Graphs connected by any shared transaction are kept in the same split;
training fails if a leakage-free validation set cannot be formed. The `best`
model is selected by sample-weighted validation loss. The test directory remains
separate and evaluation rejects shared transactions between train and test.

Evaluation treats `anomaly` as the positive class and reports accuracy, balanced
accuracy, anomaly precision/recall/F1, ROC AUC, average precision, and a confusion
matrix. Interactive plots are disabled by default and can be enabled with
`testing.show_plots`.

Checkpoints produced by the old random-feature/address-to-address pipeline are
not compatible with this corrected representation and must be retrained.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover deterministic feature extraction, transaction accounting,
preservation of repeated relationships, labels, and GEXF round trips.
