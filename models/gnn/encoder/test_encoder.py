"""Test this model on the shared pipeline (cache, best-weights hook, threshold).

Run from the repository root. Equivalent to `python cli.py tune-threshold --hyperparams models/gnn/encoder/hyperparams.json` followed by `python cli.py test-gat --hyperparams models/gnn/encoder/hyperparams.json`.
The first prototype script (random 2-dimensional features, hard-coded paths)
is in git history.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from cli import _get_logger  # noqa: E402
from models.gnn.gat.hyperparams import GatHyperParams  # noqa: E402

HYPERPARAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hyperparams.json")

if __name__ == "__main__":
    logger = _get_logger(level="INFO")
    hyperparams = GatHyperParams(HYPERPARAMS)
    from models.gnn.gat.test_gat import TestGAT
    from models.gnn.gat.threshold import tune_threshold

    if hyperparams.testing.anomaly_threshold == "auto":
        tune_threshold(hyperparams, logger)
    results = TestGAT(hyperparams, logger).test()
    logger.info("Test results: %s", {key: value for key, value in results.items() if key != "confusion_matrix"})
