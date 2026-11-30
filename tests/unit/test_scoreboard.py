import pytest

from success_monitor.scoreboard import Scoreboard
from success_monitor.verdict import judge

pytestmark = pytest.mark.unit


def test_a_successful_episode_that_was_guessed_right_counts_everywhere() -> None:
    board = Scoreboard().record(judge(probability=0.9, actual_success=True))

    assert board == Scoreboard(episodes=1, robot_successes=1, classifier_correct=1)


def test_a_failed_episode_that_was_guessed_wrong_only_counts_as_an_episode() -> None:
    board = Scoreboard().record(judge(probability=0.9, actual_success=False))

    assert board == Scoreboard(episodes=1, robot_successes=0, classifier_correct=0)
