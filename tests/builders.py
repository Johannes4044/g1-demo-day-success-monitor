"""Small helpers that build test data by hand, without files or a simulator."""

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
