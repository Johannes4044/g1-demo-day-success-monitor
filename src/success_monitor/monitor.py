"""Watch an episode frame by frame and predict, once per interval, whether it will succeed."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from success_monitor.arm import Arm
from success_monitor.frame import Frame, FrameBuffer
from success_monitor.predictor import Predictor


@dataclass(frozen=True)
class Prediction:
    """One live guess: at time t, how likely the episode is to succeed."""

    t: float
    probability: float  # smoothed, for the screen
    raw: float  # what the predictor said about this prefix alone


class LiveMonitor:
    """Feeds the frames of one episode at a time to a predictor."""

    def __init__(self, predictor: Predictor, arm: Arm) -> None:
        """Watch episodes in which `arm` does the task."""
        self._predictor = predictor
        self._arm = arm
        self._buffer = FrameBuffer()

    def on_frame(self, t: float, state: npt.ArrayLike) -> Prediction | None:
        """Take the next frame; return a prediction when one is due."""
        self._buffer.append(Frame(t, np.asarray(state, dtype=np.float64)))
        return None
