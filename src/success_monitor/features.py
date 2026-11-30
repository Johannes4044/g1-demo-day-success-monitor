"""Turn the first seconds of an episode into one row of numbers a model can learn from."""

import numpy as np

from success_monitor.arm import ARM_JOINTS, HAND_JOINTS, Arm
from success_monitor.frame import FloatArray

# Two times closer than this are the same moment: 0.1 * 3 is 0.30000000000000004, not 0.3.
TIME_TOLERANCE_S = 1e-9

STATISTICS = ("mean", "std", "min", "max", "last")
FEATURE_NAMES = ["seconds"] + [
    f"{statistic}_{kind}{index}"
    for statistic in STATISTICS
    for kind, count in (("arm", ARM_JOINTS), ("hand", HAND_JOINTS))
    for index in range(count)
]


def prefix_features(times: FloatArray, states: FloatArray, arm: Arm) -> FloatArray:
    """Summarise the frames seen so far.

    Returns one value per entry of FEATURE_NAMES: the time since the start, then each of the
    STATISTICS for every joint of the active arm and hand.
    """
    if len(times) == 0:
        raise ValueError("an empty prefix has no features")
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


def prefix_ends(times: FloatArray, interval: float) -> list[int]:
    """Where an episode is cut into prefixes, as end indices (exclusive).

    One cut includes the first frame at or after each whole multiple of `interval`; the last
    cut is the whole episode. This is exactly where LiveMonitor asks for a prediction, so a
    model is trained on the same prefixes it later sees.
    """
    ends = []
    k = 1
    while (cut := k * interval - TIME_TOLERANCE_S) <= times[-1]:
        first_at_or_after = int(np.searchsorted(times, cut, side="left"))
        ends.append(first_at_or_after + 1)
        k += 1
    if not ends or ends[-1] != len(times):
        ends.append(len(times))
    return ends
