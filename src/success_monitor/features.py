"""Turn the first seconds of an episode into one row of numbers a model can learn from."""

import numpy as np

from success_monitor.arm import Arm
from success_monitor.frame import FloatArray


def prefix_features(times: FloatArray, states: FloatArray, arm: Arm) -> FloatArray:
    """Summarise the frames seen so far.

    Returns the time since the start, then, for each joint of the active arm and hand, its
    mean, standard deviation, minimum, maximum and latest value.
    """
    joints = states[:, arm.columns]
    return np.concatenate(
        [
            [times[-1]],
            joints.mean(axis=0),
            joints.std(axis=0),
            joints.min(axis=0),
            joints.max(axis=0),
            joints[-1],
        ]
    )
