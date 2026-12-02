"""Train a predictor on the prefixes of recorded episodes, and measure how early it knows."""

import numpy as np
import numpy.typing as npt

from success_monitor.episodes import RecordedEpisode
from success_monitor.features import prefix_ends, prefix_features
from success_monitor.frame import FloatArray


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
    """Split episode names into train and test, so no episode is in both."""
    raise NotImplementedError
