"""Watch an episode frame by frame and predict, once per interval, whether it will succeed."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from success_monitor.arm import Arm
from success_monitor.features import TIME_TOLERANCE_S, prefix_features
from success_monitor.frame import Frame, FrameBuffer
from success_monitor.predictor import Predictor
from success_monitor.smoothing import smooth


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
        self._next_cut = 1
        self._smoothed: float | None = None

    def on_frame(self, t: float, state: npt.ArrayLike) -> Prediction | None:
        """Take the next frame; return a prediction when one is due."""
        self._buffer.append(Frame(t, np.asarray(state, dtype=np.float64)))
        if t < self._next_cut * 1.0 - TIME_TOLERANCE_S:
            return None
        while self._next_cut * 1.0 - TIME_TOLERANCE_S <= t:
            self._next_cut += 1
        features = prefix_features(self._buffer.times(), self._buffer.states(), self._arm)
        raw = self._predictor.probability(features)
        self._smoothed = smooth(self._smoothed, raw, 0.5)
        return Prediction(t, self._smoothed, raw)
