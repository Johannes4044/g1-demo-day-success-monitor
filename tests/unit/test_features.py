import numpy as np
import pytest
from builders import states, times
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from success_monitor.features import arm_columns, prefix_features
from success_monitor.frame import FloatArray

pytestmark = pytest.mark.unit


def test_the_left_arm_is_its_seven_arm_and_six_hand_slots() -> None:
    assert arm_columns("left") == [0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 17, 18, 19]


def test_the_right_arm_is_its_seven_arm_and_six_hand_slots() -> None:
    assert arm_columns("right") == [7, 8, 9, 10, 11, 12, 13, 20, 21, 22, 23, 24, 25]


def test_the_first_feature_is_how_long_the_episode_has_run() -> None:
    features = prefix_features(times(31), states(31), "left")

    assert features[0] == pytest.approx(1.0)


def test_each_active_joint_is_summarised_by_mean_std_min_max_and_last_value() -> None:
    joint_values = states(3)
    joint_values[:, 0] = [1.0, 2.0, 3.0]  # the left shoulder, the first active column

    features = prefix_features(times(3), joint_values, "left")

    joints = 13
    assert len(features) == 1 + 5 * joints
    assert features[1 + 0 * joints] == pytest.approx(2.0)  # mean
    assert features[1 + 1 * joints] == pytest.approx(np.std([1.0, 2.0, 3.0]))
    assert features[1 + 2 * joints] == pytest.approx(1.0)  # min
    assert features[1 + 3 * joints] == pytest.approx(3.0)  # max
    assert features[1 + 4 * joints] == pytest.approx(3.0)  # last


def test_the_idle_arm_does_not_change_the_features() -> None:
    quiet, busy = states(5), states(5)
    busy[:, 7:14] = 2.0  # the right arm moves; the left one does the task

    assert prefix_features(times(5), quiet, "left") == pytest.approx(
        prefix_features(times(5), busy, "left")
    )


@given(
    joint_values=arrays(
        np.float64,
        st.tuples(st.integers(1, 40), st.just(31)),
        elements=st.floats(-10, 10),
    ),
    arm=st.sampled_from(["left", "right"]),
)
def test_any_finite_prefix_gives_66_finite_features(joint_values: FloatArray, arm: str) -> None:
    features = prefix_features(times(len(joint_values)), joint_values, arm)

    assert features.shape == (66,)
    assert np.all(np.isfinite(features))
