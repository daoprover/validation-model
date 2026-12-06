# Detecting anomalous Bitcoin addresses from transaction graphs: a leak-free dataset and a stacked ensemble of graph neural networks and gradient boosting

Mark Cherepovskyi · Kharkiv National University of Radio Electronics · mark.cherepovskyi@nure.ua

[[Paper plan]] · [[TODO]] · [[References]]

%% Master draft. Started 2026-12-05. Sections 1–11: draft text. Paragraph ids (^p1, ^d1, …) are for review. ==Highlighted== = placeholder or mock. %%

## Abstract

%% Write last. Draft below so the shape is fixed; numbers change if e_8_3 becomes the headline. %%

Detecting illicit Bitcoin addresses from public transaction data is hard to evaluate honestly: address graphs that share transactions leak across random splits, known anomalies cluster in a few years, and a few easy ransomware families make up a large share of the labels. We build a dataset of 351,501 address graphs from seven public label sources, with white (legitimate) addresses from the same years as the anomalies and service-related whites such as exchanges and their customers, and split it so that no transaction appears in more than one part. Each graph joins the address to its transactions and counterparties, and no input carries a date. Two graph neural networks (GINE and GraphSAGE with an autoencoder) and seven gradient-boosted tree models are stacked by logistic regression. On 43,800 test graphs the ensemble reaches an average precision (AP) of 0.862 and a ROC AUC of 0.955 (one training seed per network); at its threshold it flags 61% of the anomalies with precision 0.921 and a false-alarm rate of 0.89%, and without the two dominant ransomware families its AP is 0.738. These results use chain statistics counted to the end of the chain; ==with the statistics approximated at each graph's own time, the best ensemble so far reaches AP 0.836 (update with e_8_3).== Rebuilding the dataset with harder families and a stricter split changed the measured scores far more than any change of network layer. Chain-wide statistics of the counterparties raised ensemble AP by 0.037 over three steps, and a single network gained far more from them as node inputs than from a graph-level summary of chain degree. We also report the changes that did not help.

**Keywords:** Bitcoin; anomaly detection; graph neural networks; gradient boosting; anti-money laundering; data leakage; ransomware

## 1 Introduction

%% P1 · from 2024 §1, shortened to one sentence (review) %%
Bitcoin [@nakamoto2008], launched in 2009, lets users transfer value without a trusted intermediary such as a bank: they control their own funds, and anyone can verify every transaction in the system. ^p1

%% P2 · from 2024 §1 last sentence, extended with current figures %%
However, pseudonymity, a key advantage of Bitcoin, also creates risks. Addresses are not linked to the identities of their owners, which makes the system attractive for ransomware, extortion, scams, theft and sanctions evasion [@chainalysis2026], and for terrorist financing [@mohamad]. Addresses attributed to illicit activity received at least US$154 billion in 2025, against a revised US$57.2 billion in 2024 [@chainalysis2026]. These figures are lower bounds: the first estimate for 2024 was US$40.9 billion and grew as more addresses were attributed [@chainalysis2025]. At the same time, illicit activity stays below 1% of all on-chain volume [@chainalysis2026], so a detector has to find rare cases among a large majority of legitimate users. ^p2

%% P2b · new: why Bitcoin when stablecoins carry most illicit volume %%
Most illicit volume now moves in stablecoins, 84% of it in 2025 [@chainalysis2026], but a stablecoin has an issuer that can freeze it: by late 2025, Tether and Circle had blacklisted about 5,700 wallets holding some US$2.5 billion [@elliptic2025]. Bitcoin has no issuer and no freeze function, so analysis of the transaction graph is the main way to detect its illicit use. It is also harder to analyse than an account-based token, because one user's activity is spread over many unlinked addresses (Section 2.2). ^p2b

%% Source for the Elliptic figure is a Cointelegraph report (28 Feb 2026) citing Elliptic; replace with Elliptic's own publication before submission. %%

%% P3 · from 2024 §2 paragraphs 1–2, shortened %%
Although all Bitcoin transactions are public, detecting illegal activity remains difficult. Even if one suspects that address A pays address B for illegal goods, their transactions look the same as millions of ordinary ones. The main approach is therefore to identify behavioral patterns associated with illegal activity: the fees, volumes and timing of an address's transactions, and the counterparties it deals with. An address is described as much by whom it transacts with as by what it does, so the transaction graph around it carries information that a list of its own transactions does not. ^p3

%% P4 · from 2024 §2 paragraphs 3–4, condensed. Pham and Lee used k-means (verified; the 2024 thesis said K-NN). %%
Machine learning has become the main tool for this task. Unsupervised methods such as k-means clustering, unsupervised support vector machines and Mahalanobis distance [@pham2016] need no labels, but score each node from hand-built features of user and transaction graphs, such as degrees, without learning from the graph structure. Supervised classifiers trained without regard to class imbalance can ignore the minority class: in one study, decision tree and random forest classifiers trained without class balancing on 108 malicious and 200,000 normal transactions (sampled from about 30 million) labelled every transaction as normal [@hasan2024]. Graph neural networks (GNNs), which learn from node features and topology together, have become the common choice; Section 3 reviews this work. ^p4

%% P5 · new: the gap %%
A high score on a benchmark does not yet show that a model will work in practice, because three properties of the data can inflate it. First, address graphs that share transactions can fall on both sides of a random split, so the test set leaks into training [@kapoor2023leakage; @arp2022dos]. Second, known illicit addresses cluster in a few years, so a model can learn that old activity means anomaly [@geirhos2020shortcut; @pendlebury2019tesseract]. Third, a few large ransomware families such as Cerber and Locky are easy to detect and can dominate the anomaly class, while legitimate services, which look busy and unusual, are rare among the negatives. In our own experiments, models that reached average precision (AP) 0.96–0.98 on the first version of our dataset, where Cerber and Locky were 84–87% of the test anomalies, fell to 0.65–0.68 once harder families and legitimate addresses from the same years were added (Section 9.1). ^p5

%% P6 · new: earlier work, task and contributions, from notes §1 %%
This paper extends our earlier study [@cherepovskyi2024], in which a two-layer GINE network on BitcoinHeist anomalies balanced with white addresses reported per-class F1 scores of 0.81 (white) and 0.77 (anomaly). That result is not comparable with ours: its whites were not matched to the years of the anomalies, and the rebuild described here found errors in the data and code of that setup, among them coinbase and mining-pool outputs labelled white. Here we address the issues above for one task: given a Bitcoin address, decide whether it is *white* (ordinary use) or *anomaly* (ransomware, scam, extortion, theft, a sanctioned or illicit service), using the graph of its transactions and counterparties built from a full node. Our contributions are: ^p6

1. **A large dataset with diverse labels and service-related negatives.** 351,501 address graphs from seven public label sources, with white addresses sampled from the same years as the anomalies and white addresses of exchanges, their customers, miners and Lightning nodes.
2. **A split without shared transactions.** Transaction-sharing graphs are kept together, and where a large group must be cut, the shared transactions are removed from the training graphs; an audit finds no target address and no transaction in more than one part.
3. **No date in the input.** No input contains the date of activity, and every model is also scored with an era-neutral metric that reweights white addresses to the years of the anomalies.
4. **Features at three levels.** Per node, per edge and per graph, including chain-wide statistics of every counterparty.
5. **A stacked ensemble.** Two GNNs and seven gradient-boosted tree models reach ROC AUC 0.955 and AP 0.862 on 43,800 test graphs, with precision 0.921 and recall 0.607 at a false-alarm rate of 0.89%, with chain statistics counted to the end of the chain.
6. **Reported negative results.** Label expansion, reweighting of white addresses and dataset-level hub counts did not help or leaked the label.
7. **Findings on data and node context.** Rebuilding the dataset changed the measured scores far more than any change of network layer (Section 9.1). Chain-wide counterparty statistics lift a single network far more as node inputs than as a graph-level summary of chain degree, although the two inputs also differ in content, and the trained networks depend on where each value sits (Sections 8.4–8.5).

%% Contribution 5: numbers depend on e_8_3. If the no-future ensemble is the headline, replace them and add "without information from after the address's activity". %%

%% P7 · new: outline %%
Section 2 summarises the parts of Bitcoin that the method relies on, and Section 3 reviews detection methods and public datasets. Section 4 defines the task and the requirements that follow from the gaps above. Section 5 describes the dataset and Section 6 the features and models. Section 7 gives the experimental setup, Section 8 the results, and Sections 9 and 10 discuss them and their limits. Section 11 concludes. ^p7

## 2 Background

%% Draft 1, 2026-12-05. Only what the method relies on; no mining, consensus or scripts. %%

%% B1 %%
This section summarises the parts of Bitcoin [@nakamoto2008] that the rest of the paper relies on: how value moves between addresses, what an address does and does not reveal, and which actors and transactions look unusual without being illicit. ^b1

### 2.1 Transactions and outputs

%% B2 %%
Bitcoin keeps no account balances. Its ledger is a chain of blocks, each holding a list of transactions. A transaction spends unspent transaction outputs (UTXOs) created by earlier transactions and creates new outputs, each of which locks an amount to an address. An output is always spent whole: when a payment is smaller, the rest returns to the payer as a *change* output. The difference between the input and output amounts is the *fee*, collected by the miner who includes the transaction in a block. ^b2

%% B3 · Figure 1 redraws the 2024 Figure 1 next to ours %%
A transaction can have many inputs and many outputs, and the protocol records only the two lists, not which input paid which output. A payment from A to B is therefore a transaction that spends outputs held by A and creates two new ones, one to B and one to a change address of A's wallet. Figure 1a shows the common address-to-address representation of such transfers, which has to assume a mapping from inputs to outputs; Figure 1b shows the representation used in this paper (Section 5.3), which keeps the transaction as a node of its own. ^b3

![[fig_representations.png]]

**Figure 1.** Two representations of the same payment. (a) The common address-to-address graph must assume which input paid which output. (b) Our graph keeps the transaction as a node, so the amounts on its edges are exactly those recorded on the chain. Illustration; amounts in BTC.

%% Panel (a) redraws the 2024 Figure 1. PDF for LaTeX: figures/fig_representations.pdf %%

%% B4 %%
New coins enter through the *coinbase* transaction, the first transaction of every block, which spends no earlier output and pays the block reward and the fees to the miner. The only clock is the block: each has a height, its position in the chain, and a timestamp set by its miner. We measure the lifetime of an address in blocks and take the time of day from the block timestamp (Section 5.4). ^b4

### 2.2 Addresses and wallets

%% B5 %%
An address is derived from a public key or a script and carries no identity. A wallet holds many keys, and current wallets derive a fresh address for every payment and every change output [@bip32]. One user's activity is thus spread over many addresses, and an address with only a few transactions is the normal case, not a sign of abuse. ^b5

%% B6 %%
Analysts link addresses with heuristics. The most common, *common-input ownership*, assumes that the inputs of one transaction belong to one wallet, since spending them needs all their keys [@nakamoto2008; @meiklejohn2013]. Change detection tries to tell the change output from the payment. *CoinJoin* transactions [@maxwell2013coinjoin], which merge the inputs of several users into one transaction, and mixing services [@moser2013laundering] break these heuristics on purpose, and clusters built from them need validation [@kappos2022peel]. Our co-input and change features (Section 6.1) rely on these heuristics, and a label expansion built on them failed (Section 8.7). ^b6

### 2.3 Services and illicit use

%% B7 %%
Much of the activity on chain passes through services: exchanges, payment processors, mining pools and Lightning Network nodes [@poon2016lightning]. Their addresses can have thousands or millions of transactions and many counterparties, so they look unlike ordinary users while being legitimate. Service addresses with at most 1,000 transactions, together with addresses of exchange customers, form the service-related whites of our dataset (Section 5.2). ^b7

%% B8 %%
Illicit actors leave other patterns. Ransomware and extortion ask victims to pay to a given address [@huang2018; @paquet2019; @paquetclouston2019sextortion], scams collect many small payments, and the proceeds move on through fresh addresses towards exchanges or mixers to be cashed out. A detector cannot see identities, but it can see these patterns in an address's transactions and in who its counterparties are: this is what the graph of Section 5.3 and the features of Section 6.1 describe. ^b8

## 3 Related work

%% Draft 1, 2026-12-05, from the reference review (web-verified sources, see References). %%

%% R0 %%
Work on detecting illicit Bitcoin activity follows three lines: models on hand-built features of transactions or addresses, graph neural networks on transaction graphs, and, most recently, audits of how such models are evaluated. Table 1 compares the public datasets they use. Labels R1–R6 refer to the requirements of Section 4 (Table 2). ^r0

### 3.1 Feature-based detection and address classification

%% R1 %%
Early work treated detection as anomaly detection without labels: Pham and Lee applied k-means clustering, Mahalanobis distance and unsupervised support vector machines to features of transactions and users [@pham2016]. Labelled data made supervised classification possible. Harlev et al. predicted the type of entity behind addresses, such as exchanges, mixers and gambling services, with supervised learning [@harlev2018]. Services thus leave a recognisable footprint, and a detector that never sees them as negatives can mistake that footprint for abuse (R3). ^r1

%% R2 %%
For ransomware, Akcora et al. built BitcoinHeist, an address-level dataset with topological features such as income, number of neighbours and the length of the chains that lead to an address, labelled from three earlier ransomware studies [@akcora2020; @huang2018; @paquet2019; @conti2018]. Its labels are dominated by Cerber and Locky (R5), and its rows carry the year and day of activity, so a model trained on them can separate the classes by date (R2). XRAD adds features of the addresses related to a target and treats unlabelled addresses as unlabelled rather than benign [@wang2024xrad]. Larger behaviour datasets followed: BABD-13 labels 544,462 addresses in 13 behaviour types with 148 features [@xiang2023babd], and Real-CATS pairs about 103,000 criminal addresses from Chainabuse reports with about 106,000 benign addresses of exchange customers [@shi2025realcats], the design closest to our service-related whites. Supervised models trained without regard to class imbalance can miss the minority class entirely [@hasan2024]. ^r2

### 3.2 Graph neural networks

%% R3 %%
Weber et al. released the Elliptic dataset of 203,769 transactions, 4,545 of them labelled illicit, and compared graph convolutional networks with random forests on a temporal split [@weber2019elliptic]. The random forest was the stronger model, and all methods failed after a dark-market shutdown in the test period, an early sign of how much the era of activity matters (R2). Elliptic became the standard benchmark for graph models: EvolveGCN models the sequence of graphs over time [@pareja2020evolvegcn], Alarab et al. combine graph convolution with node features [@alarab2020], GuiltyWalker adds the random-walk distance to known illicit nodes [@oliveira2021guiltywalker], and Inspection-L feeds self-supervised GNN embeddings to a random forest [@lo2023inspection], a hybrid close to our stacker. Lorenz et al. show that active learning matches a fully supervised model with 5% of the labels [@lorenz2020], and gradient-boosted trees outperform random forests on Bitcoin anti-money-laundering data [@vassallo2021]. ^r3

%% R4 %%
Address-level graph learning followed. Elliptic++ adds more than 822,000 addresses with 56 features each to the Elliptic transactions [@elmougy2023], and Elliptic2 labels about 122,000 subgraphs of address clusters inside a background graph of 49 million nodes [@bellei2024elliptic2]. BAClassifier builds a graph per address and assigns more than two million addresses to four behaviour types with a GNN [@huang2023baclassifier]. Of the published designs it is the closest to ours, but it does not examine leakage, the date of activity or operation at a low false-alarm rate. Beyond Bitcoin, synthetic transaction data avoid label noise [@altman2023aml], and GIN-based layers adapted to directed multigraphs support message passing with edge features on money-flow graphs [@egressy2024]. Reviews of graph analytics for anti-money laundering and of anomalous cryptocurrency transaction detection name class imbalance, dataset bias and inconsistent metrics as open problems [@deprez2024; @islam2026review]. Our earlier study used a two-layer GINE on BitcoinHeist anomalies balanced with white addresses [@cherepovskyi2024]; Section 1 explains why its result is not comparable with ours. ^r4

### 3.3 Evaluation and labels

%% R5 %%
Recent work has turned to how these models are evaluated. Šafář et al. reverse-engineered the features of Elliptic and found that its commonly used training and test splits are not properly isolated [@safar2026elliptic]. Liang et al. found that Elliptic++ uses a positional rather than temporal split and address features that summarise each address's full history; the illicit-class F1 of a random forest falls from 0.846 to 0.291 under their leakage-resistant pipeline, and to 0.257 with a temporal split alone [@liang2026ellipticpp]. Under a strictly inductive protocol, a random forest on the raw features outperforms GCN, GraphSAGE and GAT on Elliptic (F1 0.821 against at most 0.689), and randomly rewired graphs do better than the real one [@maganti2026]. Khaleghpour and McKinney restrict graph features to past data [@khaleghpour2026], and sender identity acts as a shortcut in Elliptic2, though not in Elliptic++ [@sender2026]. These findings repeat, for Bitcoin, the general warnings about leakage, shortcuts and temporal bias in machine learning for security [@kapoor2023leakage; @arp2022dos; @pendlebury2019tesseract]. ^r5

%% R6 %%
Two further problems concern the labels. Public ransomware lists are incomplete: clustering seeded from them, with commercial attribution labels, finds nearly four times the catalogued payments, over US$900 million [@cable2024receipts]. Labels expanded through address clustering need validation, since change and co-spending heuristics can merge unrelated users [@kappos2022peel]; our own label expansion reached the same conclusion (Section 8.7). ^r6

**Table 1.** Public Bitcoin datasets for illicit-activity detection. "—": not part of the dataset or not reported.

| Dataset | Unit | Labels | Size | Split | Service-related negatives | Known issues |
| --- | --- | --- | --- | --- | --- | --- |
| Elliptic [@weber2019elliptic] | transaction | illicit, licit, unknown | 203,769 transactions, 4,545 illicit | temporal | — | training and test splits not isolated [@safar2026elliptic]; collapse after a dark-market shutdown |
| Elliptic++ [@elmougy2023] | address and transaction | Elliptic labels, no families | 822,000+ addresses | positional | — | future information in split and features [@liang2026ellipticpp] |
| Elliptic2 [@bellei2024elliptic2] | subgraph of address clusters | labelled subgraphs | about 122,000 subgraphs | — | — | sender shortcut [@sender2026] |
| BitcoinHeist [@akcora2020] | address and day | ransomware, with families | 2.9 million rows | — | — | year and day of activity in the data; Cerber and Locky dominate |
| BABD-13 [@xiang2023babd] | address | 13 behaviour types | 544,462 addresses | random | — | licence not stated in the paper |
| BAClassifier [@huang2023baclassifier] | address graph | 4 behaviour types | 2 million+ addresses | — | — | — |
| Real-CATS [@shi2025realcats] | address | Chainabuse reports; exchange customers as benign | about 103,000 criminal and 106,000 benign (Bitcoin and Ethereum) | — | yes | no licence stated |
| Ransomwhere [@cable2022] | address | crowd-sourced ransomware payments, with families | 10,454 addresses ==(count from [@cable2024receipts]; verify for the version used)== | — | — | ransomware only; incomplete [@cable2024receipts] |
| Ours | address graph (address, transaction, counterparty) | seven sources, with families | 351,501 graphs | grouped by shared transactions, audited | yes | tip statistics (R6, Section 8.6) |

%% BABD-13: the licence reason for excluding it comes from the evolution log; cite the dataset's own terms (e.g. its Kaggle page) or keep "licence not stated". %%

### 3.4 Gaps

%% R7 %%
Four gaps run through this work, and each is answered by a requirement in Section 4. First, splits that share transactions, addresses or later information between training and test inflate scores (R1). Second, the date of activity, directly or through features that summarise an address's whole history, separates the classes without describing behaviour (R2, R6). Third, labels dominated by a few easy ransomware families and negatives without services make the task look easier than it is (R3, R5). Fourth, the works above mostly report the F1 of the illicit class, accuracy or AUC [@weber2019elliptic; @liang2026ellipticpp; @maganti2026], and rarely precision at a fixed low false-alarm rate, although the low base rate of illicit activity makes that the quantity that matters (R4). ^r7

## 4 Problem formulation and requirements

%% Draft 1, 2026-12-05, from notes §1, §2.3, §5 and the report §1, §4. %%

### 4.1 Task

%% Q1 %%
Let $a$ be a Bitcoin address and $G_a$ the graph of its transactions and counterparties (Section 5.3). The task is to learn a score $s(G_a) \in [0, 1]$ that is high when $a$ belongs to an illicit actor, from the labelled set $\mathcal{D}$ of Section 5.3. A threshold turns the score into a decision; Section 6.4 sets two thresholds, which divide addresses into flagged, reviewed and cleared. ^q1

%% Q2 %%
The positive class is 14.5% of our graphs, far above the share of illicit activity on the chain, which is under 1% of volume (Section 1). We therefore use average precision (AP), the area under the precision–recall curve, as the primary metric [@saito2015prc; @davis2006pr] and the area under the receiver operating characteristic curve (ROC AUC) as the secondary one, and we report precision and recall at operating points with few false alarms. A false alarm is the main cost: it points an investigation, or a frozen account, at a legitimate user. ^q2

### 4.2 Requirements

%% Q3 %%
Table 2 lists six requirements. Each answers one of the gaps of Section 3.4 and fixes a design choice that later sections describe. ^q3

**Table 2.** Requirements.

| ID | Requirement | Gap it answers | Design choice |
| --- | --- | --- | --- |
| R1 | No leakage between train, validation and test | random splits put graphs sharing transactions on both sides | groups of transaction-connected graphs; Louvain cut; audit; no-overlap subset (Section 5.6) |
| R2 | No absolute time in the input | anomalies cluster in 2016–2017 | time of day only (Section 5.4); era-neutral AP |
| R3 | Service-related negatives among whites | without services, any busy address looks anomalous | 99,824 service-related white addresses (Section 5.2) |
| R4 | Low false-alarm operation | few published results report operating points at a low false-alarm rate, although illicit activity is under 1% of on-chain volume | F0.5 threshold and review band (Section 6.4); recall at fixed false-alarm rate (Sections 7, 8.2) |
| R5 | Evaluation beyond dominant families | Cerber and Locky are 31% of test anomalies | per-family and macro family AP, AP without Cerber and Locky, family hold-out (Section 7) |
| R6 | No future information at prediction time | features computed with information from after the scored activity | statistics as of the graph's own time (Section 8.6) |

%% Q4 %%
R1 and R2 remove shortcuts in the data. Graphs that share a transaction carry the same subgraph, so a random split shows the model part of each test graph during training. Known anomalies cluster in 2016 and 2017 (a third of our test anomalies come from these two years), so any input that reveals the date of activity separates the classes without describing behaviour. In our first experiments, before these requirements, an absolute timestamp and white addresses drawn from 2016–2017 alone were enough to give such a shortcut; on the final data, a tree model given year features as a reference rises from AP 0.812 to 0.847, which measures the size of the shortcut that R2 removes. ^q4

%% Q5 %%
R3 and R5 make the evaluation hard where practice is hard. Exchanges, their customers, miners and Lightning nodes are busy and unusual; if they are missing among the whites, a model can score any service-like address as an anomaly and still look accurate. Ransomware families with a fixed payment pattern are easy and numerous: Cerber and Locky alone are 31% of our test anomalies. A single total AP therefore says little about scams, extortion and theft, and we report per-family results and AP without these two families next to it. ^q5

%% Q6 %%
R4 follows from the base rate [@axelsson2000baserate]. Even a small false-alarm rate produces more false alarms than true detections when anomalies are rare, so the decision threshold favours precision, and a second, lower threshold sends uncertain cases to an analyst instead of flagging them. ^q6

%% Q7 %%
R6 concerns features that describe the counterparties of an address on the whole chain (Section 6.1). Counted over all blocks up to the last block of our node (the *chain tip*, block 975,359), they include what a counterparty did after the graph's own time, which is not available when a fresh address is scored. We call these *tip statistics*, and estimates for the time of the graph's last transaction *as-of statistics*. We build as-of versions of the chain degree (set v4a) and of the node statistics and report the models that use them (Section 8.6); the graph-level activity features of set v5 exist only as tip statistics. ^q7

## 5 Dataset

%% D1 · new, from notes §2 %%
Our dataset holds 351,501 address graphs: 296,424 white and 55,077 anomaly (15.7%). Each graph is built around one labelled address. ^d1

### 5.1 Data taken from the chain

%% D2 · rewritten: the transaction model now lives in Section 2 %%
All data come from our own Bitcoin full node, synchronised up to block 975,359, so no third-party API decides what a graph contains. From each transaction we take its inputs and outputs with their addresses and amounts, its fee, its size and the timestamp of its block (Section 2.1). ^d2

### 5.2 Label sources

%% D3 · from 2024 §3.1 paragraph 2, extended %%
As the foundation of our dataset we use the BitcoinHeist ransomware dataset [@akcora2020], from which we take the flagged addresses and their family labels. BitcoinHeist merges the labels of three earlier studies [@huang2018; @paquet2019; @conti2018] and covers ransomware from 2013 to 2018, mostly the Cerber and Locky families. Ransomware alone makes the task narrow and, as Section 1 notes, easy. We therefore add the sources listed in Table 3, which bring scams, extortion, theft, sanctioned entities, mixers and darknet markets. ^d3

**Table 3.** Label sources.

| Source | Licence | Labelled addresses | Content |
| --- | --- | --- | --- |
| BitcoinHeist [@akcora2020] | CC BY 4.0 (UCI) | 20,849 anomalies | Ransomware 2013–2018, mostly Cerber and Locky |
| Ransomwhere [@cable2022] | CC BY 4.0 | 11,178 anomalies (4,565 not in BitcoinHeist) | Crowd-sourced ransomware payment addresses with family names |
| Real-CATS (Chainabuse reports) [@shi2025realcats; @chainabuse], GraphSense TagPacks [@haslhofer2021graphsense], OFAC Specially Designated Nationals (SDN) list [@ofac_sdn], Conti payments [@gray2022conti] | ==Real-CATS: no licence stated== / MIT / public | 27,994 anomalies | Scams, extortion, theft, sanctions |
| WatchYourBack tag database [@gomez2022watchyourback; @gomez2023revenue], further GraphSense TagPacks | GPL-3.0 / MIT | 124,918 anomalies | Sextortion, blackmail, clipper theft, Deadbolt ransomware, mixers, darknet markets, terrorism financing |
| Real-CATS benign set, GraphSense, WatchYourBack | ==no licence stated== / MIT / GPL-3.0 | 99,824 whites | Service-related whites: exchange customers, miners, exchange wallets, Lightning nodes |
| Block-sampled whites, 2013–2024 | — | 201,445 whites | Random participants of random transactions, from the same years as the anomalies |

%% TODO: references for Real-CATS, GraphSense TagPacks, OFAC SDN, Conti leak, WatchYourBack (see References). %%

%% D4 · from 2024 §3.1 ("augment with white addresses"), rewritten %%
White addresses are of two kinds. Block-sampled whites are random participants of random transactions, drawn from the same years as the anomalies so that the year of activity separates the classes less; they were sampled in two rounds, 88,904 and 112,541 addresses, which together cover 2013–2024. Service-related whites are exchanges, their customers, miners and Lightning nodes. They look busy and unusual but are legitimate; without them, a model learns that any service-like address is an anomaly. They were added after out-of-fold scores on the training split showed that 2.4–2.7% of whites from 2020 onward scored at least 0.8, against about 1% for earlier years, and that recent scams were the most-missed anomalies. ^d4

%% Resolved 2026-12-05 from the evolution log: whites were first resampled over 2013–2018, later top-ups added 2018–2024. The report's "2013–2018 only" line predates the top-ups. %%

%% D5 · new, from notes §2.1 rules %%
Four rules apply to every source. Only sources with an open licence (MIT, GPL-3.0, CC BY 4.0 or public domain) are used, except Real-CATS, which states no licence and is used for research only ==(decide)==. An address labelled both white and anomaly is dropped, and where anomaly sources disagree on a family, BitcoinHeist's label is kept. One white entity contributes at most 3,000 addresses, since a single exchange can publish hundreds of thousands (BitMEX alone publishes 336,000). Coinbase and mining-pool outputs are never sampled as white. We excluded Elliptic++ (no family labels), BABD-13 and OpenSanctions (licence) and the LockBit leak (stolen data). ^d5

%% CHECK: Conti leak payments are kept while the LockBit leak is excluded as stolen data. State the provenance of the Conti payment addresses (which published tag pack, which licence) or drop them; reviewers will ask. BitcoinHeist and Ransomwhere are CC BY 4.0 (verified). Real-CATS states no licence: ask the authors or write "no licence stated; used for research". The BitMEX 336,000 figure needs a source (BitMEX proof-of-reserves post) or should be dropped. %%

%% D6 · new, from notes §2.1 %%
Many labelled addresses yield no graph. Of the 242,646 addresses added in the last version of the dataset, 128,626 never received a transaction, mostly unpaid sextortion addresses, and 15,741 had more than 1,000 transactions, the limit of our graph construction. This is why about 178,000 unique labelled anomaly addresses become 51,077 anomaly graphs. The limit costs few anomalies: of 2,936 Ransomwhere addresses without a graph, 2,933 never received a transaction. ^d6

%% CHECK: 178,000 = Table 3 anomaly rows minus the 6,613 Ransomwhere addresses already in BitcoinHeist; take the exact unique count from the merged address table. %%

### 5.3 From an address to a graph

%% D7 · from 2024 §3.1.2, graph definition replaced %%
For each labelled address $a$ we build a directed graph $G_a = (V, E)$ with two node types, $V = V_A \cup V_T$, where $V_A$ are addresses and $V_T$ are transactions. Every transaction that spends from $a$ or pays to $a$ is a node of $V_T$; addresses with more than 1,000 transactions get no graph (Section 5.2). For each such transaction $t$, an edge joins every input address $u$ to $t$ and an edge joins $t$ to every output address $v$: ^d7

$$
E = \{(u, t) : u \in \operatorname{in}(t)\} \cup \{(t, v) : v \in \operatorname{out}(t)\}, \quad t \in V_T .
$$

%% D8 · new, the design argument from notes §2.2 %%
This representation keeps the money flow without inventing the input-to-output mapping that the protocol does not record; the address-only graph of Figure 1a has to guess it. Every node is at most two steps from $a$: address, transaction, counterparty. A transaction with more than 100 counterparties keeps only 100 of them. Figure 2 shows the parts of such a graph and the roles of the counterparties that the features of Section 6.1 refer to. ^d8

%% CHECK: the 100-counterparty cap — random (seeded) sample or first 100? Applied in the GEXF or at caching? Is the target always kept? %%

![[fig_graph_anatomy.png]]

**Figure 2.** Anatomy of an address graph. Transactions $t_1, t_2$ pay the target $a$; $t_3$ spends from it. Counterparties are senders ($s$), receivers ($r$), co-recipients ($q$, paid in the same transaction as $a$) and co-inputs ($c$, spent together with $a$). Every address node except $a$ carries chain statistics (Section 6.1). Illustration.

%% D9 · from 2024 §3.1.3, corrected: the label is per graph %%
The dataset is the set $\mathcal{D} = \{(G_{a_i}, y_i)\}_{i=1}^{N}$ with $N = 351{,}501$, where $y_i \in \{0, 1\}$ labels the graph of address $a_i$ as white (0) or anomaly (1). The task is thus binary graph classification. ^d9

%% D10 · new, from notes §2.2 pipeline %%
Each build reads every block of the node once in parallel: a first pass counts the transactions of every labelled address, and a second collects the transactions of those with 1–1,000 and samples the block-sampled whites. Later label sources were added by top-up builds that only add missing graphs. Each graph is stored as a GEXF file and parsed once into a tensor cache about 40 times smaller. ^d10

### 5.4 Time of day instead of time

%% D11 · from 2024 §3.1.1, kept almost as written %%
Rather than using the exact transaction time, we keep only the part of the day in which the transaction was confirmed. This prevents the model from learning calendar periods, for example classifying all transactions from one month as anomalous; known anomalies cluster in 2016 and 2017 (requirement R2). Let $t$ be the block time as a UNIX timestamp and $h = \lfloor t / 3600 \rfloor \bmod 24$ its hour in UTC. The time label is ^d11

$$
t_{\text{label}} =
\begin{cases}
0, & 6 \le h < 12 \quad \text{(morning)}\\
1, & 12 \le h < 18 \quad \text{(afternoon)}\\
2, & 18 \le h < 24 \quad \text{(evening)}\\
3, & 0 \le h < 6 \quad \text{(night)}
\end{cases}
$$

%% D12 · new %%
It enters the model as a one-hot vector on each edge (Section 6.1). No feature at any level holds a year or an absolute time. Chain statistics counted to the chain tip still carry a graph's age indirectly; the era-neutral metric and the as-of variant (R6, Section 8.6) control for this. ^d12

### 5.5 Validation of the pipeline

%% D13 · new, from notes §2.2 checks %%
We checked the pipeline against independent sources. For 15,715 transactions, the parsed data matched the node's own block output with no mismatch. For 98 sampled graphs (63 checked against blockchain.info and 35, including 3 large ones, against mempool.space), every transaction matched the data shown by these explorers. White sampling was reproduced exactly on 25 of 25 blocks, and an automatic validator passed 22 of 22 checks on labels, target node, transaction count and time bounds, including a comparison with a separate address index (electrs). ^d13

### 5.6 Split

%% D14 · new, from notes §2.3 %%
A random split of address graphs leaks: two graphs that share a transaction carry the same subgraph, and one may land in train while the other lands in test. A temporal split, the usual remedy, is not usable here: in an early version of the data it left the test set with no anomalies. We therefore split by groups. Graphs that share a transaction form one group and stay on the same side (requirement R1). Grouping alone is not enough: in a first attempt, one connected group of 31,834 graphs held most families and left only Cerber for validation and test. A group of more than 100 connected graphs is therefore cut with Louvain community detection [@blondel2008]. Groups are assigned stratified by family and graph size, so the three parts have matching graph-size distributions; Table 4 gives their sizes and anomaly shares. ^d14

%% CHECK (reproducibility): Louvain weights, resolution and seed; graph-size bins; target ratios and assignment rule; whether any graphs were excluded from split_v4 (146 were from split_v3). Candidate appendix. %%

**Table 4.** Split (split_v4) and what each part is used for (Section 7).

| Part | Graphs | Anomalies | Anomaly share | Used for |
| --- | --- | --- | --- | --- |
| Train | 263,219 | 42,031 | 16.0% | fitting the network weights and the trees |
| Validation | 44,482 | 6,684 | 15.0% | choosing epochs, tree settings, stacker weights and thresholds |
| Test | 43,800 | 6,362 | 14.5% | scoring once, with every choice fixed |
| Total | 351,501 | 55,077 | 15.7% | |

%% D15 · new %%
Where a clean cut is impossible, the shared transactions are removed from the training graphs rather than dropping whole graphs; 73,271 training graphs were pruned this way. The final audit finds no target address and no transaction in more than one part. Of the test graphs, 38 have a graph-level feature vector identical to a training graph, all with the same label. ^d15

%% CHECK: "every test family also appears in train" was audited for split_v3; re-check for split_v4 before stating it. %%

%% D16 · new %%
One weaker form of overlap remains: test and training graphs can share counterparty addresses through different transactions. In total, 7,963 test graphs (18%) share no counterparty with any training graph, and we report results on this subset as well (Section 7). ^d16

%% D17 · new %%
Figure 3 shows what the test set contains. Ransomware with a fixed payment pattern is the largest anomaly category, and the categories theft, terrorism financing and sanctions have only 34–255 graphs each. Three quarters of the white graphs are random addresses from the chain; the service-related whites are mostly exchange customers. Throughout the paper, a *family* is the label a source gives (Cerber, sextortion scam) and a *category* groups families by kind of crime. ^d17

![[fig_test_composition.png]]

**Figure 3.** Composition of the test set: 6,362 anomaly graphs by category and 37,438 white graphs by kind. Log scale.

%% Dataset versions v1–v4 (notes §2.4) go to §8 Discussion: "data mattered more than architecture". %%

## 6 Method

%% M0 %%
Figure 4 shows the model. Two graph neural networks read the graph itself; seven gradient-boosted tree models read a summary of it as a fixed vector of graph-level features. The two kinds make different errors, and a logistic regression on their nine scores outperforms every individual member. This section describes the features (6.1), the networks (6.2), the tree models (6.3) and the stacker with its decision rule (6.4). ^m0

%% Figure 4: pipeline. Address graph → (a) GINE and SAGE+AE on node and edge features, (b) graph-level features → 7 tree models → 9 logits → logistic regression → flag / review / clear. A draft is in the notes doc, section 4. %%

### 6.1 Features

%% M1 %%
Features exist at three levels: per node and per edge for the networks, and per graph for the tree models. Graph-level set v3 (82 features) also enters the networks' readout (Section 6.2). The graph-level chain sets v4 and v5 are used by the tree models only; the networks read chain statistics on their nodes (Table 5). ^m1

%% M2 %%
**Node features.** Each node carries 12 values (Table 5). The first seven describe the node inside its graph: five aggregates of its transactions, log-scaled because amounts span many orders of magnitude, and two type flags. The next five describe an address on the whole chain: four statistics (how many transactions it appears in, how fast and for how long it was active, and how often it receives) and a flag that marks nodes carrying them. These chain statistics come from two passes over all blocks up to block 975,359, which recorded the transaction count and the first and last block of every one of the 156,820,326 addresses that appear as counterparties in our graphs. ^m2

**Table 5.** Node features.

| Group | Features | Count |
| --- | --- | --- |
| Aggregates, log-scaled | total sent, total received, number of transactions, total fees, mean transaction value | 5 |
| Type flags | node is a transaction; node is the target address | 2 |
| Chain statistics of an address | log number of transactions on the whole chain; log transactions per block of lifetime; log lifetime in blocks; share of its transactions in which it receives | 4 |
| Has-statistics flag | 1 when the node carries chain statistics | 1 |

%% M3 %%
Transaction nodes hold zeros in the five chain-statistic features. So does the target address, by design. Chain statistics were computed only for addresses that occur as counterparties in our graphs, so whether a target has them depends on whether other sampled graphs contain it; anomalies are collected in clusters and whites at random, so this would reveal the label. The statistics therefore describe only the neighbourhood of the target, never the target itself. ^m3

%% M4 %%
**Edge features.** Each edge carries 8 values (Table 6): the amount, fee and size of the payment, the time of day of Section 5.4 as a one-hot vector, and a direction flag, because every edge is added in both directions so that messages can flow both ways. ^m4

**Table 6.** Edge features.

| Group | Features | Count |
| --- | --- | --- |
| Payment | log amount, log fee, log transaction size | 3 |
| Time of day | one-hot over four 6-hour UTC intervals (Section 5.4) | 4 |
| Direction | 1 for the reverse copy of an edge | 1 |

%% M5 %%
**Graph-level features.** Five cumulative sets describe a graph as a fixed vector (Table 7). Set v1 has 34 features and v5 has 115. We call a counterparty's number of transactions on the whole chain its *chain degree*. A sixth set, v4a (103 features), replaces the chain degree of v4 with an estimate for the graph's own time (the tip count scaled by the share of the counterparty's lifetime that had passed, assuming uniform activity) and adds each counterparty's age at that time (R6). ^m5

%% CHECK (reproducibility): Table 7 groups need per-feature definitions in an appendix (peel chains, sweeps, dust, round amounts, bursts, latency, change reuse, "time to empty" from the report is missing from the v3 row). Also: log base, multiplicity of counterparties, whether co-inputs enter v4/v5. %%

**Table 7.** Graph-level feature sets. Each set contains the previous one.

| Set | Adds | Total | What the new features describe |
| --- | --- | --- | --- |
| v1 | 34 | 34 | Graph size and shape (5); the target address: sent, received, transactions, fees, balance, degrees (10); its transactions: fees, outputs, input and output counts, coinbase share (10); edge amounts and sizes (3); received amounts, with the share of round ones (3); activity of the neighbours (2); share of night-time transactions (1) |
| v2 | 31 | 65 | Wallet co-inputs: addresses spent together with the target (6); counterparties: senders, receivers, repeats, change reuse (7); timing: activity span, holding time, gaps, bursts, active days (8); amounts: repeated sizes, dust, spread, round outgoing (5); spend shape: two-output and batch spends (5) |
| v3 | 17 | 82 | How it is paid: batch withdrawals, personal wallets, fresh payers (4); spread and concentration of received amounts, including the Gini coefficient (5); how fast money moves on: latency, sweeps, peel chains, fresh destinations (7); entropy of the hour of day (1) |
| v4 | 18 | 100 | Chain degree of the counterparties, separately for senders, receivers and co-recipients: how many, mean and maximum log transaction count on the whole chain, share of service-like counterparties (1,000 or more transactions), share of value through them, share of one-shot counterparties (2 or fewer transactions) |
| v5 | 15 | 115 | Chain activity of the same three groups: mean and maximum log activity rate, mean log lifetime, share of receiving transactions, share that never spent |

%% M6 %%
Each step follows from the errors of the one before. Set v1 describes what the address did. Sets v2 and v3 describe how it did it: who pays it, in what amounts, and how fast the money leaves. They aim at scams and theft, where the graph is small and the address's own totals say little. Sets v4 and v5 describe who the counterparties are on the whole chain: an address paid from an exchange and cashing out to an exchange looks different from one that deals only with one-shot addresses. The node statistics of Table 5 give the same chain-wide view to the networks, per neighbour instead of as a graph average, so that the network sees where in the graph a service sits. ^m6

%% M6b %%
The chain tables were checked before use. All 574,326,962 counterparty rows of the graph-level features resolve to the degree table, every counterparty was observed on the chain, and none has fewer chain transactions than transactions inside a graph. For the 266,698 addresses that the dataset scans had counted independently, the two counts are identical. For the node statistics, one pass re-read all 351,501 graph files, replayed the sampling and pruning of the graph cache, and matched every address node (296.8 million of 311.9 million nodes) to the chain tables; 13 checks passed, including an exact comparison of 3.06 million sampled node values. ^m6b

%% Chain statistics in v4, v5 and on the nodes are counted to the chain tip. The as-of version (v4a, node_chain_asof) is the R6 check, Section 8.6. %%

### 6.2 Graph neural networks

%% Draft 1, 2026-12-05. Built on 2024 §4 (notation, head), updated to the current model. Items marked CHECK must be confirmed against the code. %%

%% M7 %%
Both networks share one body (input projection, residual blocks, readout and head). They differ in the message-passing layer and, for SAGE+AE, in the node autoencoder in front of it. Figure 5 shows the body. We write a graph as $G = (V, E)$ with node features $x_v \in \mathbb{R}^{12}$, edge features $e_{uv} \in \mathbb{R}^{8}$ (Section 6.1), the target address $a \in V$ and the graph-level feature vector $g \in \mathbb{R}^{82}$ (set v3). Every edge is present in both directions, marked by the direction flag, and $\mathcal{N}(v)$ is the set of neighbours of $v$. ^m7

%% Figure 5: block diagram of the shared body. Input projection → 3 × residual block (Conv · LayerNorm · ELU · Dropout, skip connection) → readout (mean, max, target, graph features) → head. Inset: the two Conv options, GINE and SAGE+AE. %%

**Input projection.** A linear layer maps each node to the hidden width $d = 128$: ^m8a

$$
h_v^{(0)} = W_{\text{in}}\, x_v + b_{\text{in}} .
$$

**Residual blocks.** Three residual blocks [@he2016resnet] with layer normalisation [@ba2016layernorm], ELU activation [@clevert2016elu] and dropout [@srivastava2014dropout] update the node states: ^m8

$$
h_v^{(l)} = h_v^{(l-1)} + \operatorname{Dropout}\!\Big(\operatorname{ELU}\big(\operatorname{LayerNorm}\big(\operatorname{Conv}^{(l)}(h^{(l-1)})_v\big)\big)\Big), \qquad l = 1, 2, 3 .
$$

Every node is at most two steps from the target (address, transaction, counterparty); three blocks were a fixed design choice and were not tuned. The skip connection keeps each node's own state when a block adds little. ^m8b

**GINE layer.** In GINE (graph isomorphism network with edge features) [@hu2020], the message from a neighbour is its state plus a projection of the features of the connecting edge. Messages are summed and passed, with the node's own state weighted by a trainable $\varepsilon$, through a two-layer multilayer perceptron (MLP) of width 128: ^m10

$$
\operatorname{Conv}(h)_v = \operatorname{MLP}\Big( (1 + \varepsilon)\, h_v + \sum_{u \in \mathcal{N}(v)} \operatorname{ReLU}\big(h_u + W_e\, e_{uv}\big) \Big).
$$

Amounts and fees thus shape every message directly. Because the messages are summed rather than averaged, the layer keeps how many counterparties a node has [@xu2019gin], which matters for telling a service from an ordinary user. The network has about 180,000 parameters. ^m10b

%% CHECK: parameter counts 179,973 / 217,761 in the report are for the f2 networks (7 node, 65 graph features). A reviewer's reconstruction gives 182,789 (GINE) and 221,222 (SAGE+AE) for the final networks, assuming W_g width 128 and a BatchNorm inside the GINE MLP (PyG default). Confirm with sum(p.numel()) on the v_12_0 checkpoints and replace "about". %%

%% CHECK: ReLU inside the sum and the activation inside the MLP follow the PyG GINEConv default. %%

**SAGE+AE layer.** GraphSAGE [@hamilton2017] has no edge input, so each node first receives the mean of its incident edge features, $\tilde{x}_v = \big[\, x_v \,\Vert\, \tfrac{1}{|\mathcal{N}(v)|} \sum_{u \in \mathcal{N}(v)} e_{uv} \,\big]$. A node autoencoder compresses $\tilde{x}_v$ to a code of 16 numbers and reconstructs it: ^m11

$$
z_v = f_{\text{enc}}(\tilde{x}_v) \in \mathbb{R}^{16}, \qquad \hat{x}_v = f_{\text{dec}}(z_v),
$$

where $f_{\text{enc}}$ has layers of width 128, 128 and 16 and $f_{\text{dec}}$ mirrors it. The message-passing layer averages the neighbours' states and adds a separate transform of the node's own state: ^m11b

$$
\operatorname{Conv}(h)_v = W_1\, h_v + W_2 \, \frac{1}{|\mathcal{N}(v)|} \sum_{u \in \mathcal{N}(v)} h_u .
$$

The reconstruction loss makes the code keep a compact description of each node beyond what the label needs, which is intended to regularise the classifier [@le2018supervisedae]. The autoencoder is trained jointly with the classifier, and its 16-number code, not the raw features, enters message passing: for SAGE+AE the input projection reads $z_v$ in place of $x_v$. The network has about 220,000 parameters. ^m11c

%% Resolved from the report §3.2: the code z_v enters message passing. %%

**Readout.** Three summaries of the graph are joined with a projection of the graph-level features: the mean and the maximum over all nodes, and the final state of the target address: ^m9

$$
r = \Big[\ \tfrac{1}{|V|}\textstyle\sum_{v \in V} h_v^{(3)} \ \Big\Vert\ \max_{v \in V} h_v^{(3)} \ \Big\Vert\ h_a^{(3)} \ \Big\Vert\ \operatorname{ReLU}\big(\operatorname{LayerNorm}(W_g\, g + b_g)\big)\ \Big].
$$

%% CHECK: width of the graph-feature projection W_g (128 assumed). %%

**Head.** As in our earlier model [@cherepovskyi2024], a fully connected layer with normalisation and dropout maps the readout to two class probabilities: ^m9b

$$
u = \operatorname{Dropout}\big(\operatorname{ReLU}(\operatorname{LayerNorm}(W_{h} r + b_{h}))\big), \qquad \hat{y} = \operatorname{softmax}(W_{o}\, u + b_{o}).
$$

Compared with the 2024 model (two GINE layers of width 16 and max pooling only), the body is wider and deeper, has skip connections, and reads the target and the graph-level features directly. ^m9c

**Loss.** Both networks minimise the class-weighted negative log-likelihood over the graphs of a batch; SAGE+AE adds the reconstruction error with weight $\lambda = 0.1$: ^m9d

$$
\mathcal{L} = -\frac{1}{B} \sum_{i=1}^{B} w_{y_i} \log \hat{y}_{i, y_i} \; + \; \lambda \, \frac{1}{|V_B|\, D} \sum_{v \in V_B} \big\lVert \tilde{x}_v - \hat{x}_v \big\rVert_2^2 ,
$$

where $w_0, w_1$ are the class weights, $V_B$ the nodes of the batch and $D$ the dimension of $\tilde{x}_v$, so that the second term is the mean squared reconstruction error. ^m9e

%% CHECK: class weights (inverse frequency assumed) and whether the reconstruction error is a mean over nodes and features. %%

### 6.3 Gradient-boosted tree models

%% M12 %%
Each tree model is a histogram gradient-boosted tree classifier [@friedman2001gbm; @ke2017; @pedregosa2011] on one graph-level feature set. Boosting adds one regression tree $f_m$ per round to a logit, $F_M(g^{(k)}) = F_0 + \eta \sum_{m=1}^{M} f_m(g^{(k)})$, where $g^{(k)}$ is the vector of feature set $k$ and $\eta$ the learning rate, for up to $M = 2{,}000$ rounds and early stopping on 10% of the training graphs. The setting with the best validation AP is taken from a grid of 8 settings (4 for set v1): $\eta$ from 0.02 to 0.1, 31 to 255 leaves, L2 penalty 0 to 3, minimum leaf size 20 to 100 and feature subsampling 0.5 to 1.0. ^m12

%% M13 %%
There are seven members: the sets v1, v3, v4 and v5, and v3, v4 and v5 a second time with family-balanced weights. In the balanced variants, an anomaly $i$ of a family with $n_{f(i)}$ training graphs gets the weight ^m13

$$
\omega_i = c \, n_{f(i)}^{-1/4}, \qquad c = \frac{|\{ i : y_i = 1 \}|}{\sum_{i : y_i = 1} n_{f(i)}^{-1/4}} ,
$$

so that small families count more while the total anomaly weight stays the same. Balancing costs a tree model no AP (0.812 against 0.811 for set v3) but raises its macro family AP from 0.162 to 0.170 and lowers its false alarms from 0.84% to 0.64%, which is why both variants are members. ^m13b

### 6.4 Stacker and decision

%% M14 %%
The stacker [@wolpert1992stacking; @ting1999stacking] is a logistic regression on the logits $\ell_i = (\ell_i^{(1)}, \dots, \ell_i^{(9)})$ of the nine members, fitted on the validation split with L2 penalty ($C = 1$), where $\sigma$ is the logistic function: ^m14

$$
p_i = \sigma\big(\beta_0 + \beta^{\top} \ell_i\big).
$$

Section 8.1 gives the learned weights. ^m14b

%% M15 %%
A false alarm on a legitimate user costs more than a missed anomaly (R4), so the decision threshold $\tau$ maximises $F_{0.5}$, in which, with $\beta = 0.5$, recall $R$ counts half as much as precision $P$ [@vanrijsbergen1979], on out-of-fold stacker predictions for the validation split (5-fold cross-validation within that split). Threshold choice alone matters: on the first dataset version, a graph attention network with ROC AUC 0.992 gave precision 0.822 and 528 false alarms at the default threshold of 0.5, and 0.924 with 187 false alarms at its validation-tuned threshold. ^m15

$$
F_{\beta} = (1 + \beta^2)\, \frac{P \cdot R}{\beta^2 P + R}, \qquad \beta = 0.5 .
$$

%% M16 %%
Following the reject option of [@chow1970reject], a second, lower threshold $\tau_r$ is the highest threshold at which the out-of-fold validation predictions reach recall 0.9. Each address then receives one of three decisions: ^m16

$$
\text{decision}(a) =
\begin{cases}
\text{flag}, & p(a) \ge \tau \\
\text{review}, & \tau_r \le p(a) < \tau \\
\text{clear}, & p(a) < \tau_r
\end{cases}
$$

## 7 Experimental setup

%% Draft 1, 2026-12-05, from notes §4.5, §5, report §3.5, §4 and the evolution log. %%

%% E1 %%
Every model is trained on the training split, selected and calibrated on the validation split, and scored once on the test split: epochs, hyperparameters, stacker weights and thresholds are never chosen on test. The development of features and members, however, was sequential and guided by test results, and Sections 8.4 and 8.7 report that sequence as it happened. All results in Sections 8.1–8.6 are on the same 43,800 test graphs, so all numbers there are directly comparable; results in Section 8.7 marked as pilot or earlier dataset version are not. ^e1

%% E1a · new, 2026-12-06 (counts: split_v4 split_report; roles: train_gat.py, train_tabular.py, ensemble.py) %%
**Data used at each stage.** Every model uses the three parts of Table 4 in the same way. Only the training part (263,219 graphs, 42,031 anomalies) fits model parameters: the weights of the networks and the trees of the gradient-boosted models, which hold out a random 10% of it to stop boosting early. The validation part (44,482 graphs, 6,684 anomalies) makes every choice: the epoch of each network (best validation AP), the setting of each tree model from its grid, the stacker weights, and the thresholds, which are chosen by maximum $F_{0.5}$ on five-fold out-of-fold stacker scores. The test part (43,800 graphs, 6,362 anomalies) is scored once, with everything fixed. The three parts come from the grouped split of Section 5.6 and share no target address and no transaction. ^e1a

%% E1b · new, 2026-12-06 %%
**Seeds.** A seed is the starting value of a random-number generator. Fixing it makes a run repeatable; changing it shows how much a result depends on chance rather than on the method. In a network, the seed sets the initial weights, the dropout masks and the order in which training graphs are grouped into batches. In a tree model, it sets which 10% of the training graphs are held out for early stopping and, for the grid settings that use them, the random subsets of features. The seed does not change the data: the split, the counterparty cap of Section 5.3 and the five validation folds of the stacker use their own fixed seed (42) and are the same in every run. Single-model results use seed 42; repeats use seeds 43 and 44 and are reported as mean ± standard deviation over the three seeds. ^e1b

%% CHECK (reviewer risk): report validation AP for the selections in Tables 11 and 14 (e.g. e_8_1 vs e_8_0 vs e_8_2) to show the same choices follow from validation; or build a sealed second test set from labels published after the snapshot. %%

%% E0 · notation %%
We use three kinds of labels. Dataset versions D1–D4 are the four builds of the dataset (Section 9.1), D4 being the final one. Feature sets v1–v5 and v4a are the graph-level sets of Table 7. Steps S1–S5 are the stages of the ensemble on D4 (Section 8.4), S5 being the final ensemble. ^e0

%% E2 %%
**Training.** Both networks use the settings of Table 8; only the message-passing layer and the autoencoder differ. Each network trains on one GPU with 12 GB of memory, and one run on the final dataset takes 7–9 hours. Training is limited by disk reads, not computation: with about 35% of time in I/O wait, warming the page cache raised throughput from 3.8 to 11–16 steps per second, about 8 minutes per epoch. A full pass over the chain for the degree table takes about 2 hours. The implementation uses PyTorch [@paszke2019pytorch], PyTorch Geometric [@fey2019], scikit-learn [@pedregosa2011] and NetworkX [@hagberg2008]. ^e2

**Table 8.** Training settings of the graph neural networks.

| Setting | Value |
| --- | --- |
| Hidden width, blocks, dropout | 128, 3, 0.3 |
| Optimizer | AdamW [@loshchilov2019], learning rate $10^{-3}$, weight decay $10^{-4}$, gradient clipping at norm 1.0 |
| Learning-rate schedule | reduce on plateau: factor 0.5, patience 3 epochs, minimum $10^{-5}$ |
| Batch | 64 graphs, at most 150,000 nodes |
| Epochs | up to 60; early stopping after 10 epochs without improvement |
| Model selection | best validation AP |
| Loss | class-weighted negative log-likelihood; plus $0.1 \times$ reconstruction error for SAGE+AE |
| Seeds | 42; 43 and 44 for the repeats of earlier networks (the final networks have one seed so far) |

%% E3 %%
**Metrics.** Table 9 lists what we report and why. Each metric guards against one way in which a score can look better than it is. ^e3

**Table 9.** Metrics.

| Metric | Definition | Why it is reported |
| --- | --- | --- |
| Average precision (AP) | area under the precision–recall curve | primary metric; anomalies are 14.5% of graphs |
| ROC AUC | area under the ROC curve | ranking quality without a threshold |
| Precision and recall at the threshold | threshold from validation by maximum $F_{0.5}$ | the operating point a user would get |
| False-alarm rate | flagged white graphs / all white test graphs | cost for legitimate users (R4) |
| Recall at a fixed false-alarm rate | recall where the false-alarm rate reaches a given value | the part of the ROC curve used in practice |
| Era-neutral AP and ROC AUC | white graphs reweighted to the year distribution of the anomalies | a model must not score by "old means anomaly" (R2) |
| AP without Cerber and Locky | the two dominant families removed from test | they are 31% of test anomalies and easy (R5) |
| Per-family and macro family AP | each family against all white graphs; mean over the 36 families with at least 10 test graphs | a total hides weak families (R5) |
| No-overlap AP | on the 7,963 test graphs that share no counterparty with any training graph | indirect overlap must not carry the result (R1) |
| Family hold-out | train without one family, measure it on test | whether unseen families are detected |

%% E4 %%
**Statistical checks.** Differences between ensembles are tested with a paired bootstrap [@efron1993bootstrap] over the test graphs, with 1,000 resamples, and reported with 95% intervals. To measure the effect of random initialisation, the ensembles of steps S2–S4 were rebuilt with every member retrained on seeds 42, 43 and 44; for S1 only the networks were reseeded. The data and the test graphs stay the same; only the random choices listed under Seeds change. ^e4

%% Reviewer risk: the bootstrap resamples graphs independently although test graphs come in groups; consider a group (cluster) bootstrap over split groups and repeated group splits for the tree models. %%

%% E5 %%
**Checks on the chain statistics.** Chain-wide statistics are where leakage is easiest: four precise values can identify an address, and values counted to the chain tip contain later activity. We therefore score the trained networks with the node statistics changed at test time only. Rounding and Gaussian noise test whether the network memorised addresses. Shuffling the statistics among the address nodes of a graph tests whether their position in the graph matters. Replacing one statistic by its mean measures what each contributes. Statistics estimated as of each graph's own time measure the dependence on later activity (R6). For the graph-level chain features, the same questions are asked with coarsened values, the no-overlap subset, the era-neutral metric, a year-feature control and family hold-out. ^e5

%% Baselines: none yet besides the members themselves. Planned (TODO): the 2024 GINE [@cherepovskyi2024] retrained on split_v4; logistic regression and random forest on set v1. Add their rows to Table 10 when run. %%

## 8 Results

%% Draft 1, 2026-12-05, from notes §6, report §5 and the evolution log. All numbers on the 43,800 test graphs of split_v4. Figures 6–8 are drafted as charts in the notes doc, sections 6.2–6.6. %%

%% X1 %%
On the 43,800 test graphs the best ensemble reaches AP 0.862 and ROC AUC 0.955. At its threshold it flags 4,191 graphs with precision 0.921 and recall 0.607, a false-alarm rate of 0.89%. These figures use chain statistics counted to the chain tip; Section 8.6 gives the result with statistics approximated at each graph's own time. ^x1

### 8.1 Members and ensemble

%% X2 %%
Table 10 compares six of the nine members (the three family-balanced tree models are omitted), grouped by input, with the ensemble. Among the tree models, each feature set adds to the one before: the behavioural features of sets v2 and v3 (counterparties, timing, amounts, cash-out) add 0.052 AP over set v1, and the chain degree of the counterparties adds a further 0.026 (v3 to v4). The best tree model reaches AP 0.842, against 0.847 and 0.848 for the two networks: tree models on hand-built features come within 0.006 AP of graph neural networks, in line with results on tabular data [@grinsztajn2022trees] and on the Elliptic benchmark [@weber2019elliptic]. The ensemble adds 0.014 AP over its best member. ^x2

**Table 10.** Single models and the ensemble on the test set (seed 42; Section 8.1 gives seed means). Precision and recall at each model's own validation threshold. Rows v3 to v5 of the tree models also have a family-balanced twin in the ensemble, not shown.

| Model | Input | AP | ROC AUC | Era-neutral AP | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| Tree model, set v1 | 34 graph features | 0.760 | 0.911 | 0.739 | 0.903 | 0.463 |
| Tree model, set v3 | 82 | 0.812 | 0.934 | 0.792 | 0.916 | 0.537 |
| Tree model, set v4 | 100 | 0.838 | 0.946 | 0.819 | 0.928 | 0.555 |
| Tree model, set v5 | 115 | 0.842 | 0.948 | 0.824 | 0.922 | 0.571 |
| GINE | graph with node statistics, and 82 graph features | 0.847 | 0.949 | 0.831 | 0.929 | 0.570 |
| SAGE+AE | same | 0.848 | 0.949 | 0.832 | 0.920 | 0.590 |
| Ensemble | all nine members | 0.862 | 0.955 | 0.845 | 0.921 | 0.607 |

%% X2b %%
The tree models are stable across seeds: AP 0.8116 ± 0.0003 with set v3, 0.8369 ± 0.0011 with v4 and 0.8429 ± 0.0008 with v5 (mean ± standard deviation over seeds 42, 43 and 44). In the stacker, the largest weights go to the tree model on set v5 (0.37), GINE (0.30) and SAGE+AE (0.18). ^x2b

%% CHECK: these e_8_1 weights appear only in the notes; the log gives 0.37 for GINE and 0.40 for the f5 tree model in e_8_2. Confirm from the e_8_1 stacker file and name which set-v5 model (plain or family-balanced) gets 0.37. %%

%% Baseline rows to add: 2024 GINE on split_v4; logistic regression and random forest on set v1. %%

### 8.2 Ranking and operating points

%% X3 %%
Figure 6 shows the precision–recall curves. The two networks and the tree model on set v5 trace almost the same curve although they read different inputs; the gap up to the ensemble is the part of their errors that they do not share. The two kinds fail on different families: with earlier members, the networks reached AP 0.524 (SAGE+AE) and 0.294 (GINE) on CryptoWall against 0.028 for the tree model, while the tree model led on giveaway scams (0.403 against 0.329 for SAGE+AE and 0.267 for GINE). ^x3

%% Figure 6: precision–recall curves of tree model v1, tree model v5, GINE, SAGE+AE and the ensemble; 20 recall levels per model (notes doc §6.2). %%

%% X4 %%
ROC AUC sums up the whole ROC curve, but only its left part matters in practice: beyond a few percent of false alarms, the volume of cases exceeds what analysts can review. Figure 7 shows recall at fixed false-alarm rates. In that region the ensemble's recall is 1.6–3 percentage points higher than that of the best single model. Compared with the ensemble of step S4 (Table 11), whose networks had no chain statistics on the nodes, it finds 3,809 instead of 3,648 anomalies at 300 false alarms, and its AP is 0.014 higher (95% paired bootstrap interval 0.012–0.016). ^x4

%% Figure 7: recall at false-alarm rates of 0.1% to 5%, per model (notes doc §6.3). %%

%% X5 %%
At its threshold the ensemble flags 3,859 of the 6,362 test anomalies and raises 332 false alarms among the 37,438 white graphs (Figure 8). Each model uses its own validation threshold, so the confusion matrices compare operating points, not rankings. The $F_{0.5}$ threshold falls on a flat part of its curve: across seeds of the S2 ensemble with only the networks reseeded, it moved between 0.63 and 0.68 and precision between 0.912 and 0.924, while AP varied by 0.0003. We therefore compare versions by AP, ROC AUC and recall at fixed false-alarm rates, not by the single operating point. ^x5

%% Figure 8: confusion matrices of GINE, SAGE+AE, the previous ensemble and the final ensemble at their own thresholds (notes doc §6.4). %%

%% X6 %%
The review band of Section 6.4 extends this. Its lower threshold sends 6,290 more graphs to review, 1,812 of them anomalies; flag and review together catch 89.1% of the anomalies, and the review tier holds 12.0% of the white graphs. Figure 9 shows why a single threshold cannot do this: the middle of the score range holds both classes, and any one cut either misses these anomalies or flags the 4,478 whites beside them. ^x6

%% Figure 9: score distribution of the final ensemble, 37,438 whites and 6,362 anomalies in 20 bins, with both thresholds marked (notes doc §6.6). %%

%% X6b %%
The test set has 14.5% anomalies, far more than real traffic. At an assumed rate of $\pi = 0.01$, the same recall $R = 0.607$ and false-alarm rate $\mathrm{FAR} = 0.0089$ give the flag tier a precision of about 0.41, computed as $\pi R / (\pi R + (1 - \pi)\,\mathrm{FAR})$. The flag tier is thus a strong filter but not an automatic verdict. ^x6b

### 8.3 Families and years

%% X7 %%
Figure 10 shows recall for the twelve largest anomaly families of the test set. The ensemble is at least as good as both networks in all twelve. Its gain is largest where both are weak: +0.07 recall for investment scams and for reported ransomware without a family name, and +0.06 for darknet markets. Cerber, Locky and Deadbolt are detected by every model, which is why total AP says little about the rest. Without Cerber and Locky the ensemble reaches AP 0.738; the mean over the 36 families with at least ten test graphs, the macro family AP, is 0.21. For reference, a random ranking scores the family's share of its own graphs plus all white graphs, for example AP 0.0006 for a family of 24 graphs. ^x7

%% Figure 10: recall by family, GINE, SAGE+AE and the ensemble, 12 largest families, 5,241 test graphs (notes doc §6.5). %%

%% X8 %%
The node statistics did not help every family equally. Against the ensemble of step S4, Locky, CryptXXX, blackmail and sextortion improved, while CryptoWall (47 test graphs) fell from AP 0.358 to 0.152, and AP for giveaway and impersonation scams also decreased. The ensemble's strength also depends on the year: recall is 0.98 and 0.95 for the 2,109 test anomalies from 2016 and 2017, the years of Cerber and Locky, and between 0.31 and 0.61 for every year from 2018 to 2024. ^x8

### 8.4 What each step added

%% X9 %%
Table 11 follows the ensemble through the development steps on D4. A further round of graph-level features (set v3) left it unchanged; the chain-wide statistics of the counterparties raised it, first as graph-level features for the tree models and then as node features for the networks. The gains of steps S3 and S4 (+0.018 and +0.006 AP) are ten to thirty times the seed standard deviation. ^x9

**Table 11.** Ensemble after each development step on D4. Mean ± standard deviation over seeds 42, 43 and 44.

| Step | What changed | AP | ROC AUC | AP over 3 seeds |
| --- | --- | --- | --- | --- |
| S1 | first ensemble on D4 (graph-level set v2) | 0.826 | 0.941 | 0.8241 ± 0.0015 (networks reseeded; tree models fixed) |
| S2 | graph-level set v3 | 0.825 | 0.941 | 0.8243 ± 0.0006 |
| S3 | chain degree of the counterparties in the tree models (set v4) | 0.843 | 0.949 | 0.8420 ± 0.0006 |
| S4 | chain activity added (set v5) | 0.848 | 0.950 | 0.8479 ± 0.0006 |
| S5 (final) | chain statistics on every node of the networks | 0.862 | 0.955 | ==one seed== |

%% X10 %%
The chain degree gain survives the checks of Section 7. With values coarsened to half a log unit, the set-v4 model's AP falls only from 0.838 to 0.835. From set v3 to set v4, AP rises from 0.846 to 0.860 on the test graphs that share no counterparty with training, and from 0.792 to 0.819 under the era-neutral metric. Because degree is counted to the chain tip, it partly encodes a graph's age: among white graphs the senders' mean log degree correlates 0.38 with the graph's year. With year features added to both models as a control, the gain shrinks from +0.026 to +0.015 AP, and within 2013–2018 alone it is +0.008. With one family removed from training, AP on that family improves for five of the six largest families outside Cerber and Locky (blackmail 0.243 to 0.303, for example) and falls only for Deadbolt. By permutation, the receivers' maximum chain degree and the share of one-shot co-recipients matter most. The activity features add a smaller step (+0.006 AP), and that step comes only from test graphs that share a counterparty with training. ^x10

%% X11 %%
For a network on its own, chain information helps far more on the nodes than as a graph-level input. Given chain degree as graph-level input, GINE moves from AP 0.806 to 0.813; given degree, activity rate, lifetime and receive share on each node, it reaches 0.847. SAGE+AE goes from 0.812 to 0.820 and to 0.848. The two inputs differ in content as well as placement, since the networks were not given the activity features as graph-level input. Each network alone then matches the ensemble of step S4 (AP 0.848). The per-node gain, relative to the same network without chain input, holds on the era-neutral metric (+0.049 and +0.043 AP) and on the test graphs without a shared counterparty (+0.028 and +0.023). ^x11

### 8.5 What the networks read from the node statistics

%% X12 %%
Table 12 scores the trained networks with the node statistics changed at test time only. ^x12

**Table 12.** GINE and SAGE+AE scored with modified node statistics; no retraining.

| Node statistics at test time | GINE AP | GINE ROC AUC | GINE AP, no shared counterparty | SAGE+AE AP |
| --- | --- | --- | --- | --- |
| Unchanged | 0.847 | 0.949 | 0.855 | 0.848 |
| Rounded: logs to 0.5, share to 0.1 | 0.848 | 0.949 | 0.855 | 0.847 |
| Rounded: logs to 1.0, share to 0.25 | 0.847 | 0.948 | 0.855 | 0.846 |
| Gaussian noise, sd 0.25 on logs, 0.05 on share | 0.845 | 0.948 | 0.853 | |
| Shuffled among the address nodes of each graph | 0.743 | 0.905 | 0.786 | 0.768 |
| Transaction count replaced by its mean | 0.664 | 0.870 | 0.767 | 0.630 |
| Activity rate replaced by its mean | 0.755 | 0.910 | 0.814 | |
| Lifetime replaced by its mean | 0.752 | 0.911 | 0.804 | |
| Receive share replaced by its mean | 0.845 | 0.947 | 0.851 | |
| All removed | 0.498 | 0.712 | 0.708 | 0.551 |

%% X13 %%
Coarse rounding, which leaves many addresses with identical values, changes AP by at most 0.002, so the networks rely on magnitudes rather than on identifying individual addresses. Moving the same values to the wrong nodes of the same graph at test time costs 0.10 AP for GINE and 0.08 for SAGE+AE, more than the whole per-node gain: the trained networks depend on where each statistic sits, which a per-graph summary cannot express. The transaction count matters most, activity rate and lifetime about equally, and the receive share hardly at all. ^x13

### 8.6 Chain statistics as of the graph's own time

%% X14 %%
The chain statistics above are counted to the chain tip, so for an old graph they include what its counterparties did afterwards (R6). Table 13 compares each model with the same model built on as-of statistics. These are estimated from each counterparty's tip count, first block and last block under the assumption of uniform activity; the estimate still starts from tip counts and last blocks, so it approximates, but does not guarantee, the absence of later information. For the node statistics, 71% of nodes keep the same values and the mean log transaction count falls by 0.21. ^x14

**Table 13.** Chain statistics to the chain tip and as of the graph's own time.

| Model | Chain statistics | AP | ROC AUC | Era-neutral AP |
| --- | --- | --- | --- | --- |
| Tree model, set v3 | none | 0.812 | 0.934 | 0.792 |
| Tree model, set v4 | to the tip | 0.838 | 0.946 | 0.819 |
| Tree model, set v4a | as of the graph | 0.829 | 0.943 | 0.807 |
| Ensemble S2 | none | 0.825 | 0.941 | 0.802 |
| Ensemble S3 (v4 tree models) | to the tip | 0.843 | 0.949 | 0.821 |
| Ensemble S3 with v4a tree models instead | as of the graph | 0.836 | 0.946 | 0.813 |
| GINE trained on tip statistics, scored with tip statistics | to the tip | 0.847 | 0.949 | 0.831 |
| GINE trained with tip statistics, tested with as-of statistics | trained: tip; tested: as-of | 0.778 | | |
| SAGE+AE trained with tip statistics, tested with as-of statistics | trained: tip; tested: as-of | 0.799 | | |
| GINE trained on as-of statistics | as of the graph | ==pending== | | |
| Ensemble with as-of chain degree and as-of node statistics | as of the graph | ==pending (e_8_3)== | | |

%% X15 %%
For the graph-level features, the as-of degree keeps about two thirds of the AP gain of the tip degree (0.017 of 0.026, Table 13; 55% under the era-neutral metric) and passes the same checks: AP 0.8297 ± 0.0009 over three seeds, unchanged under coarsening, and higher on the no-overlap subset (0.846 to 0.851). A large part of the degree signal therefore survives an estimate that discounts later activity; because the estimate still uses tip counts and last blocks, this does not prove that the signal is free of later information, and part of the lost gain may be due to the estimate itself. The node statistics depend on the future more strongly. A GINE trained with tip statistics and tested with as-of statistics falls to AP 0.778, below a GINE without any statistics (0.806), and to 0.728 on the graphs without a shared counterparty; SAGE+AE falls to 0.799. ^x15

%% X16 %%
The ensemble result of 0.862 therefore holds for judging past addresses with today's chain. With chain statistics approximated at the graph's own time, the best result so far is AP 0.836 (Table 13, ensemble S3 with as-of tree models), an upper bound for a strictly no-future setting. ==Result of the GINE trained on as-of statistics and of the all-as-of ensemble to be added.== ^x16

%% CHECK: e_6_1 members — the sources name one v4a tree model (v_10_2) but S3 has two v4 tree models (plain and family-balanced). If e_6_1 swaps two tip models for one as-of model, say so in Table 13. %%

### 8.7 Negative results

%% X17 %%
Table 14 lists the changes that did not help. Several looked promising on a single number and failed a control, so we report them as results. ^x17

%% CHECK: the strong family balancing on D1 picked the best epoch by macro family AP — on which split? If test, say so in §7. %%

%% CHECK: "1.5 hops" in the sources — define the two larger variants exactly. Hub count: the report gives test AP 0.839 (validation 0.840), the log 0.840; "0.84" used. %%

**Table 14.** Changes tested and not adopted.

| Change | Result | Decision |
| --- | --- | --- |
| Label expansion by co-spending: co-inputs of weak-category anomalies inherit their label (48,199 labels) | tree model AP 0.812 → 0.755 (0.789 at weight 0.3); lower in every category, even ransomware it did not touch | rejected |
| Reweighting white addresses (6 variants by type and year) | AP 0.811–0.812 in five variants, where only precision moved against recall; 0.789 with exchange customers dropped | not used |
| Hub counts: in how many dataset graphs a counterparty appears | AP 0.812 → 0.84 only when evaluation graphs contribute to the counts; 0.755 when counted over training graphs | rejected as leakage |
| Exposure to 123,120 known anomaly addresses outside the dataset | +0.002 AP | too small |
| Family balancing in the networks (weight $n^{-1/4}$) | SAGE+AE AP −0.007; ensemble with both balanced −0.0015 AP | kept for tree models only |
| Larger graphs extending beyond the counterparties (pilot on 17,250 graphs, earlier dataset version) | AP 0.701 for our graph, 0.686 and 0.707 for two larger variants at three times the size | our graph kept |
| Graph attention network (GAT), dataset D2 | never better than SAGE+AE; about three times slower | dropped |
| Era-balanced training | +0.003 ROC AUC | not used; era-neutral metric kept |
| Strong family balancing ($n^{-1/2}$, selection by macro family AP), dataset D1 | AP −0.03 to −0.04 for GraphSAGE, SAGE+AE and GAT (GCN improved); false alarms 1.2% → 2.2% | replaced by $n^{-1/4}$ in the tree models |
| Chain degree as graph-level input of the networks | each network +0.007–0.008 AP alone; no ensemble gain (0.843 and 0.848 unchanged) | not used |
| Other combiners: other regularisation, pairwise products, disagreement features, boosted trees on the scores | test AP 0.8612–0.8620 | logistic regression kept |

%% X18 %%
Two of these rows carry a lesson beyond our models. Co-spend neighbours of reported addresses are mostly change and consolidation addresses of the same wallets: even after skipping CoinJoin-like transactions and seeds with more than 200 co-spenders, the existing model scored 71% of them below 0.5 (median 0.24), against 11–23% for reported anomalies of the same categories. Labelling them as anomalies blurs the boundary the model has to learn. Hub counts track how the dataset was collected: anomalies come in campaign clusters and whites from random sampling, so the number of dataset graphs around an address encodes its label. A signal of this kind must be measured on the whole chain, as the chain degree is, not on the labelled sample. ^x18

## 9 Discussion

%% Draft 1, 2026-12-05, from notes §2.4, §4.2, §7, report §5.2, §5.7, §6 and the evolution log. %%

### 9.1 Data and evaluation mattered more than architecture

%% S1 %%
The largest changes in our scores came from the data and the test, not from the models. Table 15 lists the four versions of the dataset, D1 to D4; each has its own test set, so scores cannot be compared between rows. On D1 the best network reached AP 0.976. An audit showed that this score rested on two ransomware families, Cerber and Locky, which were 84–87% of the test anomalies; 90% of their addresses have exactly two transactions, and a tree model on graph-level features alone reached AP 0.95–0.96. Without these two families, AP was between 0.30 and 0.58. ^s1

**Table 15.** Dataset versions. Each version has its own test set.

| Version | Train | Validation | Test | Anomalies in test | What it fixed | Best test AP (model) |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | 79,298 | 17,411 | 16,658 | 15.1% | first community-aware split | 0.976 (GraphSAGE) |
| D2 | 181,323 | 39,647 | 37,053 | 15.7% | harder families; whites from the same years as the anomalies | 0.677 (tree model, set v1) |
| D3 | 188,191 | 35,163 | 34,523 | 17.3% | matched graph sizes between parts; pruning of shared transactions | 0.842 (ensemble) |
| D4 | 263,219 | 44,482 | 43,800 | 14.5% | service-related whites and new anomaly families | 0.862 (ensemble S5) |

%% S2 %%
With harder families and whites from the same years (D2), every model fell to AP 0.65–0.68. On D3, whose parts are matched in graph size, the same tree model reached 0.791; part of this rise comes from the different test composition, so the steps cannot be ranked exactly. Graph-level features and stacking brought the ensemble to 0.842. The gain did not come from a new layer: GINE, added at this step, scored below SAGE+AE (0.812 against 0.828). We read this as the main lesson of the work: a benchmark score on Bitcoin address data is first a property of the split and the labels, and only then of the model. ^s2

### 9.2 The layer matters little; where the information sits matters

%% S3 %%
On one shared body and dataset D2, GCN [@kipf2017gcn], GraphSAGE, GAT [@velickovic2018gat] and SAGE+AE ended within 0.002 ROC AUC (0.870–0.872) and 0.027 AP (0.646–0.673) of each other, and a tree model on 34 graph features reached 0.677 AP; attention cost about three times the training time without a gain. Larger graphs did not help either. On D4, a tree model on hand-built graph features stayed within 0.006 AP of the best network. What lifted the networks to, and just past, the tree models was chain information placed on the nodes: chain degree as a graph-level input gave a network 0.007–0.008 AP; degree, activity rate, lifetime and receive share on each node gave it 0.036–0.041. Shuffling those values among the nodes of a graph at test time cost 0.08–0.10 AP, more than the whole gain, so the trained networks rely on where each value sits (Section 8.5). The value of a graph neural network here is less its layer than its ability to keep per-node context in place. ^s3

%% Reviewer risk: the layer comparison is on D2, without GINE and without tuning; a single-seed rerun of GCN/GraphSAGE/GAT on the final body and D4 would make this paragraph much stronger. A network retrained on shuffled statistics would be the clean placement control. %%

%% Layer comparison is from v2 (GINE was added in v3); consider one sentence or a small table in Section 8 if a reviewer asks for the full layer comparison on v4. %%

### 9.3 Where the false alarms come from

%% S4 %%
Service-related whites turned out to be easier than random ones. Table 16 breaks down the false alarms of the ensemble of step S2 by kind of white address. Exchanges (497 graphs) and Lightning nodes (456) raise no false alarm, and exchange customers raise 0.30%; miners (166 graphs) are too few to tell. Random addresses from the chain raise 256 of the 280 false alarms, and those from 2020–2022 are the worst (1.0–1.1%). In that ensemble, precision is therefore limited by ordinary addresses that look like victims or cash-out wallets, not by services. The service-related whites are still needed: dropping exchange customers from training lowered the test AP of the set-v3 tree model from 0.812 to 0.789, so they are easy at test time because the model has learned them. Exchange customers alone are 25% of the training graphs, which may partly explain their low false-alarm rate. Reweighting the existing whites did not change AP (Table 14); reducing these false alarms likely needs more, or more informative, random whites from recent years. ^s4

**Table 16.** False alarms of the ensemble of step S2 at its threshold, by kind of white address in the test set. Exchange addresses are those with at most 1,000 transactions.

| White addresses | Graphs | False alarms | False-alarm rate |
| --- | --- | --- | --- |
| Random sample from the chain | 28,559 | 256 | 0.90% |
| Exchange customers | 7,737 | 23 | 0.30% |
| Exchanges | 497 | 0 | 0% |
| Lightning nodes | 456 | 0 | 0% |
| Miners | 166 | 0 | 0% |
| Gambling, services, donations | 23 | 1 | 4% |

%% Rerun this breakdown for the final ensemble (e_8_1) if time allows. %%

### 9.4 Using the scores

%% S5 %%
No single threshold reaches high recall at useful precision, which is why the decision has a review band. The band is where the weak categories are: for the ensemble of step S2 it lifted scam, extortion, reported ransomware and illicit services from 21–29% to 83–86% recall, while theft (255 graphs), terrorism financing (43) and sanctions (34) stayed below 70% even with review. Within the band, however, the scores separate the classes poorly. In the final ensemble (S5), 28.8% of the reviewed graphs are anomalies, twice the base rate of the test set; at a 1% base rate only about 2% would be. The band suits triage with an analyst's time; the flag tier, with precision 0.921 on the test set and about 0.41 at a 1% base rate (Section 8.2), suits prioritisation, not automatic action. ^s5

### 9.5 Unseen families

%% S6 %%
Family hold-out showed how far the models generalise. On D1, a family-balanced GraphSAGE trained without Cerber flagged only 2% of it at its threshold, although it still ranked it well above chance (AP 0.71 at a base rate of 0.39); without Locky it flagged 87%, and without the CryptoWall group 32%. On D4, chain-wide features improved the tree model's hold-out AP for five of the six largest families outside Cerber and Locky (Section 8.4); the final networks were not tested this way. New families therefore have to be added to training rather than expected from generalisation. For the families theft, romance scams, clipper malware, terrorism financing and sanctions, which have 22–86 test graphs each, the limit may be the number of independently reported addresses or the information a graph of direct counterparties holds, where these addresses look like ordinary payments: labels derived from co-spending made results worse (Section 8.7). ^s6

## 10 Limitations and threats to validity

%% L1 %%
**Future information.** The headline result uses chain statistics counted to the chain tip. It holds for judging past addresses with today's chain; for fresh addresses the current result is AP 0.836, and the as-of networks are still being measured (Section 8.6). The as-of statistics are themselves an estimate that assumes uniform activity and starts from tip counts and last blocks, so they are not strictly free of later information; exact counts at each graph's height would need a further chain pass. The target's own graph also covers its whole history up to the end block. ^l1

%% L2 %%
**Seeds.** The ensembles of steps S2–S4 were repeated with every member retrained on three seeds (standard deviation of AP about 0.0006); for S1 only the networks were reseeded (0.0015). Results on D1–D3 and the two final networks are single-seed. For earlier networks, a single GNN varied by 0.002–0.007 AP across seeds while the ensemble built on them varied by 0.0003, and averaging three seeds raised a single network by 0.005–0.007 AP. Precision and recall at the threshold vary more than AP between seeds, so the headline operating point is one draw. ==Update if the seed runs finish.== ^l2

%% L3 %%
**Weak years and categories.** Recall is high for anomalies from 2016–2017 and between 0.31 and 0.61 for every later year (Section 8.3). Total AP is carried partly by Cerber and Locky (31% of test anomalies): without them AP is 0.738, and the macro family AP is 0.21. Of the 2,503 anomalies the final ensemble misses at its threshold, 73% lie outside the top 4,191 graphs (the number the ensemble flags) of every member, so re-weighting the same members is unlikely to recover them. ^l3

%% L4 %%
**Labels.** The sources define "illicit" differently, and the anomaly class pools abuse reports, sanctions lists, mixers and ransomware datasets. Abuse reports contain addresses that were reported wrongly or never paid (Section 5.2). White addresses are sampled, not verified, so some are undiscovered anomalies. ^l4

%% L5 %%
**Coverage and overlap.** Addresses with more than 1,000 transactions have no graph, so the busiest exchange and service addresses are never scored as targets; adding 1,113 busier anomalies built from their first 1,000 transactions left tree-model AP unchanged (0.812 against 0.811). The split shares no transaction and no target address between its parts, but 82% of test graphs share at least one counterparty with a training graph; we report the 7,963 that share none. The target-exposure check of D3 (19% of test targets inside a training graph; ROC AUC 0.938 against 0.937 on exposed and unexposed graphs) was not repeated for D4. ^l5

%% L6 %%
**Era.** The era-neutral metric reweights whites to the years of the anomalies; it reduces era effects but cannot remove them. Chain statistics counted to the tip partly encode a graph's age (correlation 0.38 with the year among whites); with year features as a control, the chain-degree gain shrinks from +0.026 to +0.015 AP. ^l6

## 11 Conclusion

%% C1 %%
We built a dataset of 351,501 Bitcoin address graphs from seven public label sources, with white addresses from the same years as the anomalies and service-related whites, and split it so that no transaction is shared between its parts. A stacked ensemble of two graph neural networks and seven gradient-boosted tree models reaches AP 0.862 and ROC AUC 0.955 on 43,800 test graphs, with precision 0.921 at a false-alarm rate of 0.89%, when chain statistics are counted to the chain tip. With chain statistics approximated at each graph's own time, the best result so far is AP 0.836. ==Update with e_8_3.== ^c1

%% C2 %%
The main finding concerns method rather than model. Rebuilding the dataset with harder families and a stricter split changed the measured scores (AP 0.98 to 0.68 between D1 and D2) far more than any change of network layer (a spread of 0.027 AP on one fixed dataset). On the final test set, chain-wide context about counterparties moved the ensemble by 0.037 AP, while the two final networks differ by 0.001. That context lifts a single network far more as node inputs than as a graph-level summary of chain degree; whether placement or the added content explains the difference is not separated here. ^c2

%% C3 %%
Future work follows from the limits. The networks need as-of statistics and more seeds; the weak categories need more independently reported addresses rather than derived labels; a network given the same chain statistics as graph-level input would separate placement from content; and amounts in US dollars would remove the effect of the bitcoin price on the amount features. ^c3

## Ethics and data protection

%% Draft, needs the author's decisions. Required by Elsevier security journals. %%

Our graphs contain only public blockchain data, but pseudonymous addresses can be personal data, and the graphs include addresses of victims who paid ransoms or extortion and of exchange customers. ==We release target addresses with their labels and the derived features, not raw counterparty lists; decide.== A false alarm can harm a legitimate user (Section 4.1); the review band is designed for human triage, and the scores should not be used for automatic decisions. ==State the provenance of the Conti payment addresses, or drop them, since the LockBit leak was excluded as stolen data.== ^eth1

## Data and code availability

==To write: what is released (address list with labels, source and family; split membership; chain tables or the scripts that rebuild them; hyperparameters and seeds), where (code repository with a tagged commit and an archive DOI), and under which licence. The code since commit c59bbd8 must be committed first.==

## References

See [[References]]; LaTeX will use the BibTeX keys.
