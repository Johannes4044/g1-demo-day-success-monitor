"""Train a predictor on the prefixes of recorded episodes, and measure how early it knows."""

import numpy as np
import numpy.typing as npt

from success_monitor.episodes import RecordedEpisode
from success_monitor.frame import FloatArray


def prefix_dataset(
    episodes: list[RecordedEpisode], interval: float
) -> tuple[FloatArray, npt.NDArray[np.bool_], list[str]]:
    """Feature rows of every prefix, each labelled with how its episode ended.

    Returns the rows, the labels and, per row, the name of the episode it came from.
    """
    raise NotImplementedError
