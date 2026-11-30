"""Turn the first seconds of an episode into one row of numbers a model can learn from."""

import numpy as np

from success_monitor.frame import FloatArray


def arm_columns(arm: str) -> list[int]:
    """State columns of the arm and hand that do the task."""
    arm_start, hand_start = (0, 14) if arm == "left" else (7, 20)
    return [*range(arm_start, arm_start + 7), *range(hand_start, hand_start + 6)]


def prefix_features(times: FloatArray, states: FloatArray, arm: str) -> FloatArray:
    """Summarise the frames seen so far.

    Returns the time since the start, then, for each joint of the active arm and hand, its
    mean, standard deviation, minimum, maximum and latest value.
    """
    joints = states[:, arm_columns(arm)]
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
