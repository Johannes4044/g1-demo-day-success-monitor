import pytest
from hypothesis import given
from hypothesis import strategies as st

from success_monitor.scoreboard import Scoreboard
from success_monitor.verdict import judge

pytestmark = pytest.mark.unit


def test_a_successful_episode_that_was_guessed_right_counts_everywhere() -> None:
    board = Scoreboard().record(judge(probability=0.9, actual_success=True))

    assert board == Scoreboard(episodes=1, robot_successes=1, classifier_correct=1)


def test_a_failed_episode_that_was_guessed_wrong_only_counts_as_an_episode() -> None:
    board = Scoreboard().record(judge(probability=0.9, actual_success=False))

    assert board == Scoreboard(episodes=1, robot_successes=0, classifier_correct=0)


@given(st.lists(st.tuples(st.floats(0, 1), st.booleans()), max_size=30))
def test_counts_never_decrease_and_never_exceed_the_number_of_episodes(
    outcomes: list[tuple[float, bool]],
) -> None:
    board = Scoreboard()
    for probability, success in outcomes:
        before = board
        board = board.record(judge(probability, success))
        assert board.episodes == before.episodes + 1
        assert board.robot_successes >= before.robot_successes
        assert board.classifier_correct >= before.classifier_correct

    assert board.robot_successes <= board.episodes
    assert board.classifier_correct <= board.episodes
