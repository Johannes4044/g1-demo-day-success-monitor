import pytest
from builders import frame

from success_monitor.frame import FrameBuffer, InvalidFrameError

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("next_t", [0.5, 1.0])
def test_a_frame_that_does_not_move_time_forward_is_rejected(next_t: float) -> None:
    buffer = FrameBuffer()
    buffer.append(frame(1.0))
    with pytest.raises(InvalidFrameError, match="time"):
        buffer.append(frame(next_t))


def test_a_buffer_returns_its_times_and_states_as_arrays() -> None:
    buffer = FrameBuffer()
    buffer.append(frame(0.0, value=1.0))
    buffer.append(frame(0.5, value=2.0))

    assert len(buffer) == 2
    assert buffer.times().tolist() == [0.0, 0.5]
    assert buffer.states().shape == (2, 31)
    assert buffer.states()[:, 0].tolist() == [1.0, 2.0]


def test_an_empty_buffer_has_empty_arrays_of_the_right_shape() -> None:
    buffer = FrameBuffer()

    assert buffer.times().shape == (0,)
    assert buffer.states().shape == (0, 31)
