import numpy as np
import pytest

from success_monitor.frame import Frame, InvalidFrameError

pytestmark = pytest.mark.unit


def test_a_frame_with_the_wrong_number_of_joints_is_rejected() -> None:
    with pytest.raises(InvalidFrameError, match="31"):
        Frame(t=0.0, state=np.zeros(30))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_frame_with_a_non_finite_joint_value_is_rejected(bad: float) -> None:
    state = np.zeros(31)
    state[4] = bad
    with pytest.raises(InvalidFrameError, match="finite"):
        Frame(t=0.0, state=state)


def test_a_frame_with_a_non_finite_time_is_rejected() -> None:
    with pytest.raises(InvalidFrameError, match="finite"):
        Frame(t=np.nan, state=np.zeros(31))
