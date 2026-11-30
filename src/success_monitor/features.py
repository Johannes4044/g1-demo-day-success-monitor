"""Turn the first seconds of an episode into one row of numbers a model can learn from."""

from success_monitor.frame import FloatArray


def arm_columns(arm: str) -> list[int]:
    """State columns of the arm and hand that do the task."""
    arm_start, hand_start = (0, 14) if arm == "left" else (7, 20)
    return [*range(arm_start, arm_start + 7), *range(hand_start, hand_start + 6)]


def prefix_features(times: FloatArray, states: FloatArray, arm: str) -> FloatArray:
    """Summarise the frames seen so far."""
    raise NotImplementedError
