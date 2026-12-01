import numpy as np
import pytest
from builders import StubPredictor

from success_monitor.arm import Arm
from success_monitor.monitor import LiveMonitor

pytestmark = pytest.mark.unit

FPS = 30.0


def test_there_is_no_prediction_during_the_first_second() -> None:
    monitor = LiveMonitor(StubPredictor(), Arm.LEFT)

    predictions = [monitor.on_frame(i / FPS, np.zeros(31)) for i in range(30)]

    assert predictions == [None] * 30
