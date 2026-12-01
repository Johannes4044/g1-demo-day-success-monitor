"""Small helpers that build test data by hand, without files or a simulator."""

from dataclasses import dataclass, field

import numpy as np

from success_monitor.frame import STATE_DIM, FloatArray, Frame


def frame(t: float, value: float = 0.0) -> Frame:
    """A frame at time t whose joints all hold `value`."""
    return Frame(t=t, state=np.full(STATE_DIM, value))


def states(n: int, value: float = 0.0) -> FloatArray:
    """n frames of joint values that all hold `value`."""
    return np.full((n, STATE_DIM), value)


def times(n: int, fps: float = 30.0) -> FloatArray:
    """The timestamps of n frames recorded at `fps`, starting at 0."""
    return np.arange(n) / fps


@dataclass
class StubPredictor:
    """A predictor with canned answers, given in order; the last one repeats."""

    answers: list[float] = field(default_factory=lambda: [0.5])
    calls: int = 0

    def probability(self, features: FloatArray) -> float:
        """The next canned answer."""
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        return answer


@dataclass
class RecordingPredictor:
    """A predictor that remembers every feature row it was shown."""

    seen: list[FloatArray] = field(default_factory=list)

    def probability(self, features: FloatArray) -> float:
        """Remember the row; always 0.5."""
        self.seen.append(features)
        return 0.5
