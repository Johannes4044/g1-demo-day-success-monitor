import pytest
from builders import frame

from success_monitor.frame import FrameBuffer

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("next_t", [0.5, 1.0])
def test_a_frame_that_does_not_move_time_forward_is_rejected(next_t: float) -> None:
    buffer = FrameBuffer()
    buffer.append(frame(1.0))
    with pytest.raises(ValueError, match="time"):
        buffer.append(frame(next_t))
