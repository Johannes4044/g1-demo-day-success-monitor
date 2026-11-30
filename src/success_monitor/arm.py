"""Which arm does the task, and where its joints are in the state vector."""

from enum import Enum

ARM_JOINTS = 7  # shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw
HAND_JOINTS = 6  # thumb (2), index, middle, ring, pinky


class Arm(Enum):
    """The arm (with its hand) that does the task in an episode."""

    LEFT = "left"
    RIGHT = "right"

    @property
    def columns(self) -> list[int]:
        """State columns of this arm's joints, then its hand's."""
        arm_start, hand_start = (0, 14) if self is Arm.LEFT else (7, 20)
        return [
            *range(arm_start, arm_start + ARM_JOINTS),
            *range(hand_start, hand_start + HAND_JOINTS),
        ]
