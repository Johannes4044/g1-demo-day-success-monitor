import pytest

from success_monitor.arm import Arm

pytestmark = pytest.mark.unit


def test_the_left_arm_is_its_seven_arm_and_six_hand_slots() -> None:
    assert Arm.LEFT.columns == [0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 17, 18, 19]


def test_the_right_arm_is_its_seven_arm_and_six_hand_slots() -> None:
    assert Arm.RIGHT.columns == [7, 8, 9, 10, 11, 12, 13, 20, 21, 22, 23, 24, 25]


def test_an_arm_is_read_from_its_name_in_an_episode_file() -> None:
    assert Arm("right") is Arm.RIGHT
    with pytest.raises(ValueError):
        Arm("up")
