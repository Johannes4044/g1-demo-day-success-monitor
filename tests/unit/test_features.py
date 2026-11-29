import pytest

from success_monitor.features import arm_columns

pytestmark = pytest.mark.unit


def test_the_left_arm_is_its_seven_arm_and_six_hand_slots() -> None:
    assert arm_columns("left") == [0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 17, 18, 19]
