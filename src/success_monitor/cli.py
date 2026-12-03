"""Command line: train a predictor on a directory of recorded episodes.

uv run train-success-monitor DATA_DIR --out models/predictor.joblib --report report.json
"""

import argparse
import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from success_monitor.episodes import RecordedEpisode, load_episodes
from success_monitor.monitor import PREDICTION_INTERVAL_S
from success_monitor.predictor import BaseRatePredictor
from success_monitor.training import evaluate, split_by_episode, train_predictor


def main(argv: Sequence[str] | None = None) -> int:
    """Train, evaluate on held-out episodes, and write the model and a report."""
    args = _parse(argv)
    episodes = load_episodes(args.data)
    train, test = _split(episodes, args.test_fraction, args.seed)

    predictor = train_predictor(train, PREDICTION_INTERVAL_S, args.seed)
    base_rate = BaseRatePredictor.fit([e.success for e in train])
    scores = {
        "model": evaluate(predictor, test, PREDICTION_INTERVAL_S),
        "base_rate": evaluate(base_rate, test, PREDICTION_INTERVAL_S),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    predictor.save(args.out)
    _write_report(args, train, test, scores)
    print(f"{len(train)} training and {len(test)} test episodes")
    for name, score in scores.items():
        print(f"{name}: accuracy {score.final_accuracy:.2f}, macro F1 {score.final_macro_f1:.2f}")
    return 0


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a success predictor on recorded episodes.")
    parser.add_argument("data", type=Path, help="directory with episode_*.npz and .json")
    parser.add_argument("--out", type=Path, default=Path("models/predictor.joblib"))
    parser.add_argument("--report", type=Path, default=Path("models/report.json"))
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def _split(
    episodes: list[RecordedEpisode], test_fraction: float, seed: int
) -> tuple[list[RecordedEpisode], list[RecordedEpisode]]:
    _, test_names = split_by_episode([e.name for e in episodes], test_fraction, seed)
    test = set(test_names)
    return [e for e in episodes if e.name not in test], [e for e in episodes if e.name in test]


def _write_report(
    args: argparse.Namespace,
    train: list[RecordedEpisode],
    test: list[RecordedEpisode],
    scores: dict[str, Any],
) -> None:
    report = {
        "data": str(args.data),
        "interval_s": PREDICTION_INTERVAL_S,
        "seed": args.seed,
        "train_episodes": [e.name for e in train],
        "test_episodes": [e.name for e in test],
        **{name: dataclasses.asdict(score) for name, score in scores.items()},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
