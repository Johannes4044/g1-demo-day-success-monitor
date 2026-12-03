"""Command line: train a predictor on a directory of recorded episodes.

uv run train-success-monitor DATA_DIR --out models/predictor.joblib --report report.json
"""

import argparse
import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

from success_monitor.episodes import load_episodes
from success_monitor.monitor import PREDICTION_INTERVAL_S
from success_monitor.predictor import BaseRatePredictor
from success_monitor.training import evaluate, split_by_episode, train_predictor


def main(argv: Sequence[str] | None = None) -> int:
    """Train, evaluate on held-out episodes, and write the model and a report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("data", type=Path, help="directory with episode_*.npz and .json")
    parser.add_argument("--out", type=Path, default=Path("models/predictor.joblib"))
    parser.add_argument("--report", type=Path, default=Path("models/report.json"))
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    episodes = load_episodes(args.data)
    train_names, test_names = split_by_episode(
        [e.name for e in episodes], args.test_fraction, args.seed
    )
    train = [e for e in episodes if e.name in set(train_names)]
    test = [e for e in episodes if e.name in set(test_names)]

    predictor = train_predictor(train, PREDICTION_INTERVAL_S, args.seed)
    base_rate = BaseRatePredictor.fit([e.success for e in train])
    model_scores = evaluate(predictor, test, PREDICTION_INTERVAL_S)
    base_scores = evaluate(base_rate, test, PREDICTION_INTERVAL_S)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    predictor.save(args.out)
    report = {
        "data": str(args.data),
        "interval_s": PREDICTION_INTERVAL_S,
        "seed": args.seed,
        "train_episodes": train_names,
        "test_episodes": test_names,
        "model": dataclasses.asdict(model_scores),
        "base_rate": dataclasses.asdict(base_scores),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    print(f"{len(train)} training and {len(test)} test episodes")
    print(f"whole episodes: model {model_scores.final_accuracy:.2f} accuracy, ", end="")
    print(f"macro F1 {model_scores.final_macro_f1:.2f}; base rate {base_scores.final_macro_f1:.2f}")
    return 0
