"""Train a predictor on the prefixes of recorded episodes, and measure how early it knows."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import RandomForestClassifier

from success_monitor.episodes import RecordedEpisode
from success_monitor.features import prefix_ends, prefix_features
from success_monitor.frame import FloatArray
from success_monitor.predictor import Predictor, SklearnPredictor

FOREST_TREES = 200
FOREST_MIN_LEAF = 5  # rows of one episode look alike; small leaves would memorise episodes


def prefix_dataset(
    episodes: list[RecordedEpisode], interval: float
) -> tuple[FloatArray, npt.NDArray[np.bool_], list[str]]:
    """Feature rows of every prefix, each labelled with how its episode ended.

    Returns the rows, the labels and, per row, the name of the episode it came from.
    """
    rows, labels, names = [], [], []
    for recorded in episodes:
        for end in prefix_ends(recorded.times, interval):
            rows.append(prefix_features(recorded.times[:end], recorded.states[:end], recorded.arm))
            labels.append(recorded.success)
            names.append(recorded.name)
    return np.array(rows), np.array(labels), names


def split_by_episode(
    names: list[str], test_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    """Split episode names into train and test, so no episode is in both.

    Splitting rows instead would put early prefixes of an episode in training and later ones
    of the same episode in the test set: data leakage.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be between 0 and 1, got {test_fraction}")
    if len(names) < 2:
        raise ValueError("need at least two episodes to split")
    shuffled = [str(n) for n in np.random.default_rng(seed).permutation(sorted(names))]
    test_count = min(max(round(len(names) * test_fraction), 1), len(names) - 1)
    return sorted(shuffled[test_count:]), sorted(shuffled[:test_count])


def train_predictor(
    episodes: list[RecordedEpisode], interval: float, seed: int
) -> SklearnPredictor:
    """Fit a random forest on every prefix of the given episodes."""
    rows, labels, _ = prefix_dataset(episodes, interval)
    if labels.all() or not labels.any():
        raise ValueError("training needs both successful and failed episodes")
    forest = RandomForestClassifier(
        n_estimators=FOREST_TREES,
        min_samples_leaf=FOREST_MIN_LEAF,
        random_state=seed,
        n_jobs=-1,
    )
    return SklearnPredictor(forest.fit(rows, labels))


@dataclass(frozen=True)
class Evaluation:
    """How well a predictor judged a set of episodes."""

    accuracy_by_second: dict[int, float]  # k -> share right on the k-th prefix of each episode
    final_accuracy: float  # share right on whole episodes, the on-screen verdict
    final_macro_f1: float  # the same, balanced between successes and failures


def evaluate(predictor: Predictor, episodes: list[RecordedEpisode], interval: float) -> Evaluation:
    """Judge every prefix of every episode and score the guesses."""
    raise NotImplementedError
