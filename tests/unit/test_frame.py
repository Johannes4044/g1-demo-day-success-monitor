import numpy as np
import pytest

from success_monitor.frame import Frame

pytestmark = pytest.mark.unit


def test_a_frame_with_the_wrong_number_of_joints_is_rejected() -> None:
    with pytest.raises(ValueError, match="31"):
        Frame(t=0.0, state=np.zeros(30))
