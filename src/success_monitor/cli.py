"""Command line: train a predictor on a directory of recorded episodes.

uv run train-success-monitor DATA_DIR --out models/predictor.joblib --report report.json
"""

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Train, evaluate on held-out episodes, and write the model and a report."""
    raise NotImplementedError
