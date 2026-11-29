"""One frame of robot joint data."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Frame:
    """The robot's 31 joint values at one moment of an episode."""

    t: float
    state: FloatArray

    def __post_init__(self) -> None:
        """Refuse a state that does not fit the joint layout or is not a real number."""
        if self.state.shape != (31,):
            raise ValueError(f"expected 31 joint values, got shape {self.state.shape}")
        if not (np.isfinite(self.t) and np.all(np.isfinite(self.state))):
            raise ValueError("time and joint values must be finite (no NaN, no infinity)")
