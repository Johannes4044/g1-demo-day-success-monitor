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
        """Refuse a state that does not have one value per joint slot."""
        if self.state.shape != (31,):
            raise ValueError(f"expected 31 joint values, got shape {self.state.shape}")
