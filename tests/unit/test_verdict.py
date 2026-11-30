import pytest

from success_monitor.verdict import judge

pytestmark = pytest.mark.unit


def test_a_confident_success_guess_on_a_successful_episode_agrees() -> None:
    verdict = judge(probability=0.8, actual_success=True)

    assert verdict.predicted_success
    assert verdict.agrees


def test_a_confident_success_guess_on_a_failed_episode_disagrees() -> None:
    verdict = judge(probability=0.8, actual_success=False)

    assert verdict.predicted_success
    assert not verdict.agrees


def test_a_confident_failure_guess_on_a_failed_episode_agrees() -> None:
    verdict = judge(probability=0.2, actual_success=False)

    assert not verdict.predicted_success
    assert verdict.agrees


def test_exactly_one_half_counts_as_predicting_success() -> None:
    assert judge(probability=0.5, actual_success=True).predicted_success


def test_a_stricter_threshold_turns_the_same_probability_into_a_failure_guess() -> None:
    assert not judge(probability=0.6, actual_success=True, threshold=0.7).predicted_success
