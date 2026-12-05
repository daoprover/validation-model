import json
import logging
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from torch_geometric.loader import DataLoader

from dataset.graph_cache import (
    CachedGraphDataset,
    GraphCache,
    load_prune_map,
    NodeBudgetBatchSampler,
    THESIS_MAX_PAIRS_PER_TX,
    model_edge_dim,
    node_feature_dim,
)
from dataset.group_split import grouped_train_validation_split, transaction_overlap
from models.gnn.gat.model import graph_feature_set
from evaluation.families import family_of, family_report, family_weights, in_group
from models.gnn.gat.callbacks import BestModelCheckpoint, EarlyStopping, LastCheckpoint
from models.gnn.gat.hyperparams import GatHyperParams

sys.path.insert(1, os.path.join(sys.path[0], "../../.."))

from models.gnn.gat.model import build_model  # noqa: E402


def _finite_or_none(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _get(params, name, default):
    return getattr(params, name, default)


def _jsonable(value):
    if hasattr(value, "__dict__"):
        return {key: _jsonable(item) for key, item in vars(value).items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def graph_cache(hyperparams, logger):
    dataset = hyperparams.dataset
    return GraphCache(
        _get(dataset, "cache_dir", "./data/cache"),
        max_tx_fanout=_get(dataset, "max_tx_fanout", None),
        seed=_get(dataset, "seed", 42),
        logger=logger,
    )


_PRUNE_MAPS = {}


def prune_map(hyperparams):
    """The split's ``prune_transactions`` map (``dataset/split.py --strategy balanced``), loaded once."""
    path = _get(hyperparams.dataset, "prune_transactions", None)
    if not path:
        return None
    if path not in _PRUNE_MAPS:
        _PRUNE_MAPS[path] = load_prune_map(path)
    return _PRUNE_MAPS[path]


def cached_dataset(hyperparams, directory, label_encoder, logger, cache=None, preload=False):
    dataset = hyperparams.dataset
    return CachedGraphDataset(
        directory,
        label_encoder,
        cache or graph_cache(hyperparams, logger),
        logger=logger,
        time_feature=_get(dataset, "edge_time_feature", "time_of_day"),
        node_features=_get(dataset, "node_features", "base"),
        edge_direction=_get(dataset, "edge_direction", "forward"),
        workers=_get(dataset, "cache_workers", 4),
        preload=preload,
        prune=prune_map(hyperparams),
        graph_features=graph_feature_set(getattr(hyperparams, "model", None)),
        node_chain_table=_get(dataset, "node_chain_table", None),
        thesis_max_pairs=_get(dataset, "thesis_max_pairs", THESIS_MAX_PAIRS_PER_TX),
    )


def input_dims(hyperparams):
    dataset = hyperparams.dataset
    node_features = _get(dataset, "node_features", "base")
    return (
        node_feature_dim(node_features),
        model_edge_dim(_get(dataset, "edge_time_feature", "time_of_day"), _get(dataset, "edge_direction", "forward"),
                       node_features),
    )


def build_optimizer(training, parameters):
    """``training.optimizer``: "adamw" (default, decoupled weight decay; every run before plan v1.1) or "adam"
    (L2 weight decay, the 2024 optimiser: Adam, lr 1e-4, weight decay 5e-4; plan v1.1 C6)."""
    kind = str(_get(training, "optimizer", "adamw")).lower()
    weight_decay = _get(training, "weight_decay", 5e-4)
    if kind == "adamw":
        return torch.optim.AdamW(parameters, lr=training.learning_rate, weight_decay=weight_decay)
    if kind == "adam":
        return torch.optim.Adam(parameters, lr=training.learning_rate, weight_decay=weight_decay)
    raise ValueError(f"training.optimizer must be adamw or adam, got {kind!r}")


class GatTrainer():
    def __init__(self, hyperparams: GatHyperParams, logger: logging.Logger):
        self.hyperparams = hyperparams
        self.logger = logger

    def train_gat(self):
        hyperparams, training = self.hyperparams, self.hyperparams.training
        torch.manual_seed(training.seed)
        labels = ["anomaly", "white"]
        label_encoder = LabelEncoder()
        label_encoder.fit(labels)
        anomaly_id = int(label_encoder.transform(["anomaly"])[0])
        preload = _get(training, "preload", False)

        cache = graph_cache(hyperparams, self.logger)
        dataset = cached_dataset(hyperparams, hyperparams.dataset.train, label_encoder, self.logger, cache, preload)
        if len(dataset) == 0:
            raise ValueError(f"No .gexf training graphs found in {hyperparams.dataset.train}")

        fraction = float(hyperparams.dataset.dataset_fraction)
        if not 0 < fraction <= 1:
            raise ValueError("dataset_fraction must be in the interval (0, 1]")

        generator = torch.Generator().manual_seed(training.seed)
        selected_size = max(1, round(len(dataset) * fraction))
        selected_indices = torch.randperm(len(dataset), generator=generator)[:selected_size].tolist()

        validation_fraction = float(training.validation_split)
        if not 0 <= validation_fraction < 1:
            raise ValueError("validation_split must be in the interval [0, 1)")
        transaction_sets = dataset.transaction_sets()
        validation_directory = _get(hyperparams.dataset, "valid", None)
        has_external_validation = bool(
            validation_directory
            and os.path.isdir(validation_directory)
            and any(name.endswith(".gexf") for name in os.listdir(validation_directory))
        )
        if has_external_validation:
            validation_base = cached_dataset(hyperparams, validation_directory, label_encoder, self.logger, cache,
                                             preload)
            validation_sets = validation_base.transaction_sets()
            overlap = transaction_overlap([transaction_sets[i] for i in selected_indices], validation_sets)
            if overlap:
                raise ValueError(f"Train/validation transaction leakage detected ({len(overlap)} shared transactions)")
            if any(not s for s in [transaction_sets[i] for i in selected_indices] + validation_sets):
                raise ValueError("Every graph must contain explicit transaction nodes; regenerate legacy graphs first")
            training_indices = selected_indices
            validation_indices = list(range(len(validation_base)))
            validation_source = validation_base
        else:
            training_indices, validation_indices = grouped_train_validation_split(
                selected_indices,
                [dataset.labels[i] for i in selected_indices],
                [transaction_sets[i] for i in selected_indices],
                validation_fraction,
                training.seed,
            )
            validation_source = dataset
        excluded = list(_get(training, "exclude_families", []) or [])
        if excluded:
            # Family hold-out: these anomaly families are never seen in training or model selection.
            before = len(training_indices), len(validation_indices)
            training_indices = [i for i in training_indices if not in_group(dataset.raw_labels[i], excluded)]
            validation_indices = [i for i in validation_indices
                                  if not in_group(validation_source.raw_labels[i], excluded)]
            self.logger.info("Excluded families %s: %s training and %s validation graphs left out", excluded,
                             before[0] - len(training_indices), before[1] - len(validation_indices))
        training_labels = [dataset.labels[i] for i in training_indices]
        validation_labels = [validation_source.labels[i] for i in validation_indices]
        validation_raw_labels = [validation_source.raw_labels[i] for i in validation_indices]
        validation_dataset = torch.utils.data.Subset(validation_source, validation_indices)
        validation_nodes = [validation_source.num_nodes[i] for i in validation_indices]
        training_dataset = torch.utils.data.Subset(dataset, training_indices)
        evaluation = _get(hyperparams, "evaluation", None)
        dominant = tuple(_get(evaluation, "dominant_families", ("Cerber", "Locky")))
        min_family_count = _get(evaluation, "min_family_count", 10)

        required_labels = set(label_encoder.classes_)
        training_label_counts = Counter(training_labels)
        validation_label_counts = Counter(validation_labels)
        if set(training_label_counts) != required_labels:
            raise ValueError(f"Training split must contain both classes; got {dict(training_label_counts)}")
        if validation_indices and set(validation_label_counts) != required_labels:
            raise ValueError(f"Validation split must contain both classes; got {dict(validation_label_counts)}")
        self.logger.info("Training graphs: %s %s; validation graphs: %s %s (%s)",
                         len(training_dataset), dict(training_label_counts), len(validation_dataset),
                         dict(validation_label_counts), "directory" if has_external_validation else "training split")

        family_balance = _get(training, "family_balance", None)
        if family_balance:
            weights = family_weights([dataset.raw_labels[i] for i in training_indices],
                                     power=family_balance.get("power", 0.0), cap=family_balance.get("cap"))
            dataset.sample_weights = [1.0] * len(dataset)
            for index, weight in zip(training_indices, weights):
                dataset.sample_weights[index] = weight
            per_family = {}
            for index, weight in zip(training_indices, weights):
                family = family_of(dataset.raw_labels[index])
                count, _ = per_family.get(family, (0, weight))
                per_family[family] = (count + 1, weight)
            self.logger.info("Family balance %s; graphs and weight per family: %s", family_balance,
                             {f: (n, round(w, 3)) for f, (n, w) in sorted(per_family.items(), key=lambda x: -x[1][0])[:12]})

        max_nodes = _get(training, "max_nodes_per_batch", None)
        num_workers = _get(training, "num_workers", 0)
        loader_options = {"num_workers": num_workers, "persistent_workers": num_workers > 0}
        training_sampler = NodeBudgetBatchSampler(
            [dataset.num_nodes[i] for i in training_indices], training.batch_size, max_nodes, shuffle=True,
            seed=training.seed)
        training_loader = DataLoader(training_dataset, batch_sampler=training_sampler, **loader_options)
        validation_loader = DataLoader(
            validation_dataset,
            batch_sampler=NodeBudgetBatchSampler(validation_nodes, hyperparams.testing.batch_size, max_nodes,
                                                 shuffle=False),
            **loader_options,
        ) if len(validation_dataset) else None

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        num_classes = len(label_encoder.classes_)
        node_dim, edge_dim = input_dims(hyperparams)
        model = build_model(_get(hyperparams, "model", None), node_dim, edge_dim, num_classes).to(device)
        self.logger.info("Model %s: %s parameters, node features %s, edge features %s, device %s",
                         type(model).__name__, sum(p.numel() for p in model.parameters()), node_dim, edge_dim, device)
        optimizer = build_optimizer(training, model.parameters())
        if training.class_weighted_loss:
            total = sum(training_label_counts.values())
            class_weights = torch.tensor(
                [total / (num_classes * training_label_counts[label]) for label in label_encoder.classes_],
                dtype=torch.float, device=device)
        else:
            class_weights = torch.ones(num_classes, dtype=torch.float, device=device)
        criterion = torch.nn.NLLLoss(weight=class_weights)
        reporting_criterion = torch.nn.NLLLoss(weight=class_weights, reduction="sum")

        monitor = _get(training, "monitor", "val_loss")
        if validation_loader is None:
            monitor = "train_loss"
        mode = _get(training, "monitor_mode", "min" if monitor.endswith("loss") else "max")
        if validation_loader is None:
            mode = "min"
        scheduler_params = _get(training, "lr_scheduler", None)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=scheduler_params.get("factor", 0.5),
            patience=scheduler_params.get("patience", 3), min_lr=scheduler_params.get("min_lr", 1e-6),
        ) if scheduler_params else None

        run_dir = Path(_get(training, "checkpoint_dir", ".")) / hyperparams.meta.version
        run_dir.mkdir(parents=True, exist_ok=True)
        best_path = run_dir / "best.pt"
        best_checkpoint = BestModelCheckpoint(best_path, monitor=monitor, mode=mode, logger=self.logger)
        last_checkpoint = LastCheckpoint(run_dir / "last.pt")
        early_stopping = EarlyStopping(_get(training, "early_stopping_patience", None), monitor=monitor, mode=mode)
        history_path = run_dir / "history.jsonl"

        history, start_epoch, finished = [], 0, False
        state = last_checkpoint.load(map_location="cpu")
        if state is not None or best_path.exists():
            if not _get(training, "resume", True) or state is None:
                raise FileExistsError(
                    f"{run_dir} already holds a run; set training.resume=true to continue it "
                    f"or change meta.version (runs are never overwritten)")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if scheduler is not None and state.get("scheduler"):
                scheduler.load_state_dict(state["scheduler"])
            best_checkpoint.load_state_dict(state["best_checkpoint"])
            early_stopping.load_state_dict(state["early_stopping"])
            torch.set_rng_state(state["rng"]["torch"])
            if device.type == "cuda" and state["rng"].get("cuda") is not None:
                torch.cuda.set_rng_state(state["rng"]["cuda"].cpu())
            history = state["history"]
            start_epoch, finished = state["epoch"] + 1, state.get("finished", False)
            self.logger.info("Resuming %s from epoch %s (best %s %.5f at epoch %s)", run_dir, start_epoch,
                             monitor, best_checkpoint.best, best_checkpoint.best_epoch)
        else:
            (run_dir / "run.json").write_text(json.dumps({
                "hyperparams": _jsonable(hyperparams),
                "training_size": len(training_dataset),
                "validation_size": len(validation_dataset),
                "training_label_counts": dict(training_label_counts),
                "validation_label_counts": dict(validation_label_counts),
                "cache": str(cache.dir),
                "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }, indent=2, default=str))

        log_every = _get(training, "log_every", 200)

        def train_epoch(epoch):
            model.train()
            training_sampler.set_epoch(epoch)
            total_loss = total_weight = 0.0
            skipped, started = 0, time.time()
            steps = len(training_sampler)
            for step, data in enumerate(training_loader):
                data = data.to(device)
                optimizer.zero_grad(set_to_none=True)
                try:
                    out = model(data)
                    if family_balance:
                        per_graph = torch.nn.functional.nll_loss(out, data.y, weight=class_weights, reduction="none")
                        loss = (per_graph * data.sample_weight).sum() / (class_weights[data.y] * data.sample_weight).sum()
                    else:
                        loss = criterion(out, data.y)
                    auxiliary = getattr(model, "auxiliary_loss", None)  # e.g. autoencoder reconstruction
                    if auxiliary is not None:
                        loss = loss + auxiliary
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss encountered")
                    loss.backward()
                except torch.OutOfMemoryError:
                    # One oversized batch must not end a multi-day run; it is counted and reported.
                    skipped += 1
                    optimizer.zero_grad(set_to_none=True)
                    del data
                    torch.cuda.empty_cache()
                    self.logger.warning("Epoch %s step %s: CUDA out of memory, batch skipped", epoch, step)
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), training.clipnorm)
                optimizer.step()
                total_loss += reporting_criterion(out.detach(), data.y).item()
                total_weight += class_weights[data.y].sum().item()
                if log_every and (step + 1) % log_every == 0:
                    self.logger.info("epoch %s step %s/%s loss %.4f (%.1f steps/s)", epoch, step + 1, steps,
                                     total_loss / max(total_weight, 1e-12), (step + 1) / (time.time() - started))
            return total_loss / max(total_weight, 1e-12), skipped

        def evaluate(loader):
            model.eval()
            total_loss = total_weight = 0.0
            scores, truth = [], []
            with torch.no_grad():
                for data in loader:
                    data = data.to(device)
                    out = model(data)
                    loss = reporting_criterion(out, data.y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite validation loss encountered")
                    total_loss += loss.item()
                    total_weight += class_weights[data.y].sum().item()
                    scores.append(out[:, anomaly_id].exp().cpu())
                    truth.append(data.y.cpu())
            scores = torch.cat(scores).numpy()
            positive = (torch.cat(truth).numpy() == anomaly_id).astype(int)
            predicted = (scores >= 0.5).astype(int)
            if len(scores) != len(validation_raw_labels) or not np.array_equal(
                    positive, np.array([label != "white" for label in validation_raw_labels], dtype=int)):
                raise RuntimeError("Validation scores and family labels are misaligned")
            report = family_report(validation_raw_labels, scores, 0.5, dominant, min_family_count)
            both = len(np.unique(positive)) == 2
            return {
                "val_loss": total_loss / max(total_weight, 1e-12),
                "val_average_precision": float(average_precision_score(positive, scores)) if both else math.nan,
                "val_roc_auc": float(roc_auc_score(positive, scores)) if both else math.nan,
                "val_f1": float(f1_score(positive, predicted, zero_division=0)),
                "val_balanced_accuracy": float(balanced_accuracy_score(positive, predicted)),
                "val_accuracy": float((positive == predicted).mean()),
                # Every family counts the same (scores are in validation_raw_labels order: unshuffled loader).
                # None when undefined (e.g. no family reaches min_family_count): NaN breaks history equality.
                "val_macro_family_ap": _finite_or_none(report["macro_ap"]),
                "val_macro_family_recall": _finite_or_none(report["macro_recall"]),
                "val_ap_without_dominant": _finite_or_none(report["ap_without_dominant"]),
            }

        if finished:
            self.logger.info("Run %s already finished; nothing to train", run_dir)
        epoch = start_epoch - 1
        for epoch in range(start_epoch, training.epochs_number if not finished else start_epoch):
            started = time.time()
            training_loss, skipped = train_epoch(epoch)
            metrics = {"train_loss": training_loss}
            if validation_loader is not None:
                metrics.update(evaluate(validation_loader))
            improved = best_checkpoint(epoch, metrics, model)
            if scheduler is not None:
                scheduler.step(metrics[monitor])
            stop = early_stopping(metrics)
            entry = {
                "epoch": epoch,
                "training_loss": training_loss,
                "validation_loss": metrics.get("val_loss"),
                **{key: value for key, value in metrics.items() if key not in ("train_loss", "val_loss")},
                "learning_rate": optimizer.param_groups[0]["lr"],
                "skipped_batches": skipped,
                "best": improved,
            }
            history.append(entry)
            with open(history_path, "a") as handle:
                handle.write(json.dumps({**entry, "seconds": round(time.time() - started, 1)}) + "\n")
            self.logger.info(
                "Epoch %s: train loss %.4f%s | lr %.2e | %.0fs%s",
                epoch, training_loss,
                "".join(f", {key} {value:.4f}" for key, value in metrics.items() if key != "train_loss" and value is not None),
                optimizer.param_groups[0]["lr"], time.time() - started, " | best" if improved else "")
            finished = stop or epoch == training.epochs_number - 1
            last_checkpoint.save({
                "epoch": epoch,
                "finished": finished,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "best_checkpoint": best_checkpoint.state_dict(),
                "early_stopping": early_stopping.state_dict(),
                "rng": {"torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None},
                "history": history,
            })
            if stop:
                self.logger.info("Early stopping after %s epochs without improvement of %s",
                                 early_stopping.bad_epochs, monitor)
                break

        final_model_path = run_dir / "final.pt"
        torch.save(model.state_dict(), final_model_path)
        losses = [item["validation_loss"] if item["validation_loss"] is not None else item["training_loss"]
                  for item in history]
        return {
            "best_loss": min(losses) if losses else float("inf"),
            "best_metric": {"monitor": monitor, "value": best_checkpoint.best, "epoch": best_checkpoint.best_epoch},
            "best_model_path": str(best_path),
            "final_model_path": str(final_model_path),
            "run_dir": str(run_dir),
            "training_size": len(training_dataset),
            "validation_size": len(validation_dataset),
            "training_label_counts": dict(training_label_counts),
            "validation_label_counts": dict(validation_label_counts),
            "validation_source": "directory" if has_external_validation else "training_split",
            "history": history,
        }
