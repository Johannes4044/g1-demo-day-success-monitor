"""Small helpers that build test data by hand, without files or a simulator."""

import numpy as np

from success_monitor.frame import STATE_DIM, Frame


def frame(t: float, value: float = 0.0) -> Frame:
    """A frame at time t whose joints all hold `value`."""
    return Frame(t=t, state=np.full(STATE_DIM, value))
