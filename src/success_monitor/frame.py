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
