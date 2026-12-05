"""Training hooks: best-weights checkpoint, resumable last checkpoint, early stopping."""

import json
import math
import os
from pathlib import Path

import torch


def _atomic_save(obj, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def _atomic_write_text(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def _improved(value, best, mode, min_delta):
    if value is None or not math.isfinite(value):
        return False
    if best is None:
        return True
    return value < best - min_delta if mode == "min" else value > best + min_delta


class BestModelCheckpoint:
    """Saves the model weights whenever the monitored validation metric improves.

    ``path`` gets a plain ``state_dict`` (loadable with
    ``torch.load(path, weights_only=True)``, as ``TestGAT`` does) and
    ``path.json`` the epoch and all metrics of that epoch. Files are written
    atomically, so a crash never leaves half-written weights.
    """

    def __init__(self, path, monitor="val_loss", mode="min", min_delta=0.0, logger=None):
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.path = Path(path)
        self.monitor = monitor
        self.mode = mode
        self.min_delta = min_delta
        self.logger = logger
        self.best = None
        self.best_epoch = None

    def state_dict(self):
        return {"best": self.best, "best_epoch": self.best_epoch}

    def load_state_dict(self, state):
        self.best, self.best_epoch = state["best"], state["best_epoch"]

    def __call__(self, epoch, metrics, model):
        if self.monitor not in metrics:
            raise KeyError(f"Monitored metric {self.monitor!r} not in {sorted(metrics)}")
        value = metrics[self.monitor]
        if not _improved(value, self.best, self.mode, self.min_delta):
            return False
        previous = self.best
        self.best, self.best_epoch = value, epoch
        _atomic_save(model.state_dict(), self.path)
        _atomic_write_text(self.path.with_suffix(".json"), json.dumps(
            {"epoch": epoch, "monitor": self.monitor, "mode": self.mode, "value": value, "metrics": metrics},
            indent=2))
        if self.logger:
            self.logger.info("Saved best weights to %s (%s %s -> %.5f at epoch %s)",
                             self.path, self.monitor, "none" if previous is None else f"{previous:.5f}", value, epoch)
        return True


class LastCheckpoint:
    """Full training state after every epoch, for ``resume``."""

    def __init__(self, path):
        self.path = Path(path)

    def save(self, state):
        _atomic_save(state, self.path)

    def load(self, map_location):
        if not self.path.exists():
            return None
        return torch.load(self.path, map_location=map_location, weights_only=False)


class EarlyStopping:
    """Signals a stop after ``patience`` epochs without improvement of the monitored metric."""

    def __init__(self, patience=None, monitor="val_loss", mode="min", min_delta=0.0):
        self.patience = patience
        self.monitor = monitor
        self.mode = mode
        self.min_delta = min_delta
        self.best = None
        self.bad_epochs = 0

    def state_dict(self):
        return {"best": self.best, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, state):
        self.best, self.bad_epochs = state["best"], state["bad_epochs"]

    def __call__(self, metrics):
        value = metrics.get(self.monitor)
        if _improved(value, self.best, self.mode, self.min_delta):
            self.best, self.bad_epochs = value, 0
        else:
            self.bad_epochs += 1
        return self.patience is not None and self.bad_epochs >= self.patience
