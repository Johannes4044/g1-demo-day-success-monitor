"""One frame of robot joint data."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

# Slots of the G1's state vector: 14 arm, 12 hand and 2 head joints, then 3 base velocities.
STATE_DIM = 31


class InvalidFrameError(ValueError):
    """A frame that does not fit the joint layout or the episode's timeline."""


@dataclass(frozen=True)
class Frame:
    """The robot's joint values at one moment of an episode."""

    t: float
    state: FloatArray

    def __post_init__(self) -> None:
        """Refuse a state that does not fit the joint layout or is not a real number."""
        if self.state.shape != (STATE_DIM,):
            raise InvalidFrameError(
                f"expected {STATE_DIM} joint values, got shape {self.state.shape}"
            )
        if not (np.isfinite(self.t) and np.all(np.isfinite(self.state))):
            raise InvalidFrameError("time and joint values must be finite (no NaN, no infinity)")


class FrameBuffer:
    """The frames of one episode so far, in time order."""

    def __init__(self) -> None:
        """Start empty."""
        self._frames: list[Frame] = []

    def append(self, frame: Frame) -> None:
        """Add the next frame; it must be later than the last one."""
        if self._frames and frame.t <= self._frames[-1].t:
            raise InvalidFrameError(f"time must move forward: {self._frames[-1].t} then {frame.t}")
        self._frames.append(frame)

    def __len__(self) -> int:
        """How many frames the buffer holds."""
        return len(self._frames)

    def times(self) -> FloatArray:
        """The frames' times, shape (n,)."""
        return np.array([f.t for f in self._frames], dtype=np.float64)

    def states(self) -> FloatArray:
        """The frames' joint values, shape (n, 31)."""
        return np.array([f.state for f in self._frames], dtype=np.float64).reshape(-1, STATE_DIM)
