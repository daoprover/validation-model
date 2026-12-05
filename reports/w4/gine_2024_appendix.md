# 2024 GINE baseline: definitions and deviations (appendix material, plan v1.1 C6/C7)

Accepted by the coordinator on 2026-12-05. Code is in `dataset/graph_cache.py` (`project_address_graph`, `thesis_node_features`, `materialize_thesis`) and `models/gnn/gine/model.py` (`GraphGINE2024`).

## Network

The network is the literal 2024 class `GraphGINConv` (git `e0f4a38:models/gnn/gat/model.py`), registered as architecture `graph_gine_2024`. A test checks that the state_dict shapes and outputs are identical.

Layers, in order:
1. GINEConv (MLP in → 16 → 16, ReLU between, fixed ε = 0), then ReLU and LayerNorm(16).
2. GINEConv (MLP 16 → 16 → 16), then ReLU.
3. Global max pooling.
4. Linear 16 → 32, LayerNorm, ReLU, dropout 0.3, Linear 32 → 2, log-softmax.

Parameter count: 1,719 with thesis inputs (variant a), 1,982 with our inputs (variant b).

## Inputs

**Variant (a), thesis inputs** (`node_features: thesis_address`, forward edges):

- **Graph.** The cached typed graph, projected on the fly to addresses only:
  - **Edges.** One directed edge input address → output address for every (transaction, input, output) of the graph.
  - **Repeated pairs.** Pairs repeated across transactions stay separate edges.
  - **Self-pairs.** An address that is both an input and an output of a transaction is kept as a self-pair.
  - **Coinbase.** Coinbase transactions have no input address, so they give no edge.
- **Pair cap.** At most 100 pairs per transaction. Pairs that contain the labelled address are always kept; the rest are a seeded sample (blake2b of `42:<graph address>:<transaction node>`).
  - In a dry run on 500 graphs, 125 had at least one capped transaction.
- **Nodes.** Address nodes that are in at least one kept pair, plus the labelled address.
- **Node features (3).**
  - **Average fee:** log1p(total fees / transactions of the address in the graph). An input's fee is its value-proportional share of the transaction fee, as in the typed graph.
  - **Average amount:** log1p(`avg_transaction_value`) = log1p((sent + received) / transactions).
  - **Max time label:** the largest time label (0 morning, 1 afternoon, 2 evening, 3 night; 6-hour UTC buckets, paper Eq. 1) over the address's transactions in the graph; 0 if none has a time.
- **Edge features (6).**
  - **Amount:** log1p of the value paid to the output address.
  - **Fee:** log1p of the **full transaction fee**, as in 2024.
  - **Time label:** a one-hot of the transaction's label. One-hot followed by GINE's edge Linear is equivalent to the 2024 label embedding.

**Variant (b), our inputs** (`node_features: typed_chain`, both edge directions): the typed graph with the final node features (5 log aggregates, type flags, the four tip chain statistics and a "has statistics" flag) and edge features (amount, fee, size, time-label one-hot, direction flag). There are no graph-level features and no target readout; max pooling only, as in 2024.

## Training

The 2024 optimiser: Adam with L2 weight decay (`training.optimizer: adam`), lr 1e-4, weight decay 5e-4, batch 32.

Everything else follows the paper's protocol:
- class-weighted NLL;
- early stopping on validation AP (patience 10, at most 60 epochs);
- no LR scheduler;
- node budget of 150,000 per batch;
- F0.5 threshold chosen on validation.

## Deviations from the 2024 code (2024 bugs not reproduced)

| 2024 code | Here | Why |
| --- | --- | --- |
| Random node features when the `feature` attribute is missing (`e0f4a38:models/gnn/gat/train_gat.py:38`), which was always | Thesis features computed from the graph | bug |
| `nx.DiGraph`: a repeated (input, output) pair keeps only the last transaction's attributes (`305b090:utils/graph.py:84`) | One edge per transaction and pair | bug |
| Fee added to both endpoints of every pair, i.e. multiplied by the number of outputs (`305b090:utils/graph.py:65,75`) | Node aggregates from the typed graph (each fee counted once) | bug |
| Raw satoshi values as features | log1p-scaled values | scale (all our models use log scaling) |
| Unlimited pairs per transaction | ≤ 100 per transaction, target pairs kept | memory (up to 2,500 pairs per transaction after the 100-neighbour fanout) |
| 25 epochs, unweighted loss, no validation | Early stopping on validation AP (patience 10, cap 60), class-weighted loss | paper protocol, same for every model |
