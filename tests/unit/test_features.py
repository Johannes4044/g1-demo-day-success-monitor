import numpy as np
import pytest
from builders import states, times
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from success_monitor.arm import Arm
from success_monitor.features import FEATURE_NAMES, prefix_ends, prefix_features
from success_monitor.frame import FloatArray

pytestmark = pytest.mark.unit


def test_the_first_feature_is_how_long_the_episode_has_run() -> None:
    features = prefix_features(times(31), states(31), Arm.LEFT)

    assert features[0] == pytest.approx(1.0)


def test_each_active_joint_is_summarised_by_mean_std_min_max_and_last_value() -> None:
    joint_values = states(3)
    joint_values[:, 0] = [1.0, 2.0, 3.0]  # the left shoulder, the first active column

    features = prefix_features(times(3), joint_values, Arm.LEFT)

    joints = 13
    assert len(features) == len(FEATURE_NAMES) == 1 + 5 * joints
    assert FEATURE_NAMES[1] == "mean_arm0"
    assert features[1 + 0 * joints] == pytest.approx(2.0)  # mean
    assert features[1 + 1 * joints] == pytest.approx(np.std([1.0, 2.0, 3.0]))
    assert features[1 + 2 * joints] == pytest.approx(1.0)  # min
    assert features[1 + 3 * joints] == pytest.approx(3.0)  # max
    assert features[1 + 4 * joints] == pytest.approx(3.0)  # last


def test_the_idle_arm_does_not_change_the_features() -> None:
    quiet, busy = states(5), states(5)
    busy[:, 7:14] = 2.0  # the right arm moves; the left one does the task

    assert prefix_features(times(5), quiet, Arm.LEFT) == pytest.approx(
        prefix_features(times(5), busy, Arm.LEFT)
    )


@given(
    joint_values=arrays(
        np.float64,
        st.tuples(st.integers(1, 40), st.just(31)),
        elements=st.floats(-10, 10),
    ),
    arm=st.sampled_from(Arm),
)
def test_any_finite_prefix_gives_one_finite_value_per_feature_name(
    joint_values: FloatArray, arm: Arm
) -> None:
    features = prefix_features(times(len(joint_values)), joint_values, arm)

    assert features.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(features))


def test_an_empty_prefix_has_no_features() -> None:
    with pytest.raises(ValueError, match="empty"):
        prefix_features(times(0), states(0), Arm.LEFT)


def test_an_episode_is_cut_at_the_first_frame_of_every_second_and_at_its_end() -> None:
    # 70 frames at 30 fps: 0.0 ... 2.3 s; frames 30 and 60 are the first at 1 s and 2 s
    assert prefix_ends(times(70), interval=1.0) == [31, 61, 70]


def test_an_episode_that_ends_on_a_cut_is_not_cut_twice() -> None:
    assert prefix_ends(np.array([0.0, 0.5, 1.0, 1.5, 2.0]), interval=1.0) == [3, 5]


def test_an_episode_shorter_than_one_interval_is_one_prefix() -> None:
    assert prefix_ends(times(10), interval=1.0) == [10]


def test_cuts_do_not_drift_when_the_interval_is_not_exact_in_binary() -> None:
    # 0.1 + 0.1 + 0.1 == 0.30000000000000004, which would skip the frame at exactly 0.3 s
    ends = prefix_ends(times(10, fps=10.0), interval=0.1)

    assert ends[:3] == [2, 3, 4]
