"""Watch an episode frame by frame and predict, once per interval, whether it will succeed."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from success_monitor.arm import Arm
from success_monitor.features import TIME_TOLERANCE_S, prefix_features
from success_monitor.frame import Frame, FrameBuffer
from success_monitor.predictor import Predictor
from success_monitor.smoothing import smooth
from success_monitor.verdict import Verdict, judge

PREDICTION_INTERVAL_S = 1.0
SMOOTHING_WEIGHT = 0.5  # a new prediction counts half; the history the other half


@dataclass(frozen=True)
class Prediction:
    """One live guess: at time t, how likely the episode is to succeed."""

    t: float
    probability: float  # smoothed, for the screen
    raw: float  # what the predictor said about this prefix alone


class LiveMonitor:
    """Feeds the frames of one episode at a time to a predictor."""

    def __init__(
        self,
        predictor: Predictor,
        arm: Arm,
        interval: float = PREDICTION_INTERVAL_S,
        smoothing_weight: float = SMOOTHING_WEIGHT,
    ) -> None:
        """Watch episodes in which `arm` does the task."""
        self._predictor = predictor
        self._arm = arm
        self._interval = interval
        self._smoothing_weight = smoothing_weight
        self._start_episode()

    def on_frame(self, t: float, state: npt.ArrayLike) -> Prediction | None:
        """Take the next frame; return a prediction when one is due."""
        self._buffer.append(Frame(t, np.asarray(state, dtype=np.float64)))
        if not self._due(t):
            return None
        self._skip_cuts_up_to(t)
        return self._predict(t)

    def finish(self, actual_success: bool) -> Verdict:
        """Judge the whole episode against the true outcome, then get ready for the next.

        The verdict uses the predictor's answer for the complete episode, not the smoothed
        curve: the model was trained on that exact prefix.
        """
        verdict = judge(self._whole_episode_answer(), actual_success)
        self._start_episode()
        return verdict

    def _start_episode(self) -> None:
        self._buffer: FrameBuffer = FrameBuffer()
        self._next_cut: int = 1
        self._smoothed: float | None = None
        self._last_raw: tuple[int, float] | None = None  # (frames it was about, answer)

    def _cut_time(self) -> float:
        return self._next_cut * self._interval - TIME_TOLERANCE_S

    def _due(self, t: float) -> bool:
        return t >= self._cut_time()

    def _skip_cuts_up_to(self, t: float) -> None:
        # After a gap in the frames, predict once, not once per missed cut.
        while self._cut_time() <= t:
            self._next_cut += 1

    def _predict(self, t: float) -> Prediction:
        raw = self._ask_predictor()
        self._smoothed = smooth(self._smoothed, raw, self._smoothing_weight)
        return Prediction(t, self._smoothed, raw)

    def _whole_episode_answer(self) -> float:
        if self._last_raw is not None and self._last_raw[0] == len(self._buffer):
            return self._last_raw[1]
        return self._ask_predictor()

    def _ask_predictor(self) -> float:
        raw = self._predictor.probability(self._features())
        self._last_raw = (len(self._buffer), raw)
        return raw

    def _features(self) -> npt.NDArray[np.float64]:
        return prefix_features(self._buffer.times(), self._buffer.states(), self._arm)
