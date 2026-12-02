from unittest.mock import Mock

import numpy as np
import pytest
from builders import RecordingPredictor, StubPredictor, times
from hypothesis import given
from hypothesis import strategies as st

from success_monitor.arm import Arm
from success_monitor.features import prefix_ends, prefix_features
from success_monitor.monitor import LiveMonitor

pytestmark = pytest.mark.unit

FPS = 30.0


def test_there_is_no_prediction_during_the_first_second() -> None:
    monitor = LiveMonitor(StubPredictor(), Arm.LEFT)

    predictions = [monitor.on_frame(i / FPS, np.zeros(31)) for i in range(30)]

    assert predictions == [None] * 30


def test_the_predictor_is_asked_once_per_second_not_once_per_frame() -> None:
    predictor = Mock(spec=StubPredictor)
    predictor.probability.return_value = 0.5
    monitor = LiveMonitor(predictor, Arm.LEFT)

    for i in range(90):  # 0.0 ... 2.97 s
        monitor.on_frame(i / FPS, np.zeros(31))

    assert predictor.probability.call_count == 2  # at 1 s and at 2 s


def test_a_prediction_carries_the_smoothed_and_the_raw_probability() -> None:
    monitor = LiveMonitor(StubPredictor(answers=[0.2, 0.8]), Arm.LEFT)

    predictions = [monitor.on_frame(i / FPS, np.zeros(31)) for i in range(61)]
    first, second = (p for p in predictions if p is not None)

    assert (first.t, first.probability, first.raw) == pytest.approx((1.0, 0.2, 0.2))
    assert (second.t, second.probability, second.raw) == pytest.approx((2.0, 0.5, 0.8))


def test_the_interval_can_be_chosen() -> None:
    predictor = StubPredictor()
    monitor = LiveMonitor(predictor, Arm.LEFT, interval=0.5)

    for i in range(30):  # 0.0 ... 0.97 s
        monitor.on_frame(i / FPS, np.zeros(31))

    assert predictor.calls == 1  # at 0.5 s


def test_after_a_gap_in_the_frames_the_monitor_predicts_once_not_once_per_missed_second() -> None:
    predictor = StubPredictor()
    monitor = LiveMonitor(predictor, Arm.LEFT)

    monitor.on_frame(0.0, np.zeros(31))
    monitor.on_frame(3.5, np.zeros(31))
    monitor.on_frame(3.6, np.zeros(31))

    assert predictor.calls == 1


def test_finish_judges_the_whole_episode_and_starts_a_new_one() -> None:
    monitor = LiveMonitor(StubPredictor(answers=[0.9]), Arm.LEFT)
    for i in range(45):
        monitor.on_frame(i / FPS, np.zeros(31))

    verdict = monitor.finish(actual_success=False)

    assert (verdict.probability, verdict.predicted_success, verdict.agrees) == (0.9, True, False)
    assert monitor.on_frame(0.0, np.zeros(31)) is None  # time may start again from 0


@given(
    frames=st.integers(1, 200),
    fps=st.sampled_from([10.0, 15.0, 30.0, 50.0]),
    interval=st.sampled_from([0.1, 0.5, 1.0]),
    seed=st.integers(0, 1000),
)
def test_the_monitor_sees_exactly_the_prefixes_a_model_is_trained_on(
    frames: int, fps: float, interval: float, seed: int
) -> None:
    joint_values = np.random.default_rng(seed).normal(size=(frames, 31))
    frame_times = times(frames, fps)
    predictor = RecordingPredictor()
    monitor = LiveMonitor(predictor, Arm.RIGHT, interval=interval)

    for t, state in zip(frame_times, joint_values, strict=True):
        monitor.on_frame(t, state)
    monitor.finish(actual_success=True)

    expected = [
        prefix_features(frame_times[:end], joint_values[:end], Arm.RIGHT)
        for end in prefix_ends(frame_times, interval)
    ]
    assert len(predictor.seen) == len(expected)
    for seen, wanted in zip(predictor.seen, expected, strict=True):
        np.testing.assert_allclose(seen, wanted)


def test_an_episode_without_frames_cannot_be_judged() -> None:
    monitor = LiveMonitor(StubPredictor(), Arm.LEFT)

    with pytest.raises(ValueError, match="empty"):
        monitor.finish(actual_success=True)
