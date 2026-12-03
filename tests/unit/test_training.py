import pytest
from builders import StubPredictor, episode
from hypothesis import given
from hypothesis import strategies as st

from success_monitor.training import evaluate, prefix_dataset, split_by_episode

pytestmark = pytest.mark.unit


def test_every_prefix_becomes_a_row_labelled_with_how_its_episode_ended() -> None:
    episodes = [episode("a", success=True), episode("b", success=False, frames=40)]

    rows, labels, names = prefix_dataset(episodes, interval=1.0)

    # a: cuts at 1 s, 2 s and its end (2.47 s); b: a cut at 1 s and its end (1.3 s)
    assert rows.shape == (5, 66)
    assert labels.tolist() == [True, True, True, False, False]
    assert names == ["a", "a", "a", "b", "b"]


@given(
    count=st.integers(2, 300),
    test_fraction=st.floats(0.05, 0.95),
    seed=st.integers(0, 2**32 - 1),
)
def test_no_episode_is_in_both_train_and_test_and_none_is_lost(
    count: int, test_fraction: float, seed: int
) -> None:
    names = [f"episode_{i:03d}" for i in range(count)]

    train, test = split_by_episode(names, test_fraction, seed)

    assert not set(train) & set(test)
    assert sorted(train + test) == names
    assert train and test


@pytest.mark.parametrize("test_fraction", [0.0, 1.0, -0.2, 1.5])
def test_a_test_fraction_outside_zero_and_one_is_rejected(test_fraction: float) -> None:
    with pytest.raises(ValueError, match="test_fraction"):
        split_by_episode(["a", "b", "c"], test_fraction, seed=0)


def test_one_episode_cannot_be_split() -> None:
    with pytest.raises(ValueError, match="at least two"):
        split_by_episode(["a"], 0.5, seed=0)


def test_a_predictor_that_always_says_success_is_scored_per_second_and_at_the_end() -> None:
    episodes = [episode("a", success=True), episode("b", success=False, frames=40)]

    result = evaluate(StubPredictor(answers=[0.9]), episodes, interval=1.0)

    # a has prefixes 1, 2, 3 (all right); b has prefixes 1, 2 (both wrong)
    assert result.accuracy_by_second == {1: 0.5, 2: 0.5, 3: 1.0}
    assert result.final_accuracy == pytest.approx(0.5)
    assert result.final_macro_f1 == pytest.approx((2 / 3 + 0) / 2)


def test_the_same_seed_gives_the_same_split() -> None:
    names = [f"episode_{i:03d}" for i in range(50)]

    assert split_by_episode(names, 0.2, seed=7) == split_by_episode(names, 0.2, seed=7)


def test_a_tiny_test_fraction_still_holds_out_exactly_one_episode() -> None:
    _, test = split_by_episode([f"e{i}" for i in range(10)], 0.01, seed=0)

    assert len(test) == 1


def test_the_final_score_uses_the_last_prefix_not_an_earlier_one() -> None:
    # three prefixes: wrong, right, wrong; only the last one counts for the verdict
    result = evaluate(StubPredictor(answers=[0.1, 0.9, 0.1]), [episode("a", True)], 1.0)

    assert result.final_accuracy == 0.0


def test_a_probability_of_exactly_one_half_is_scored_as_a_success_guess() -> None:
    result = evaluate(StubPredictor(answers=[0.5]), [episode("a", True)], 1.0)

    assert result.final_accuracy == 1.0


def test_a_set_without_failures_scores_the_missing_class_as_zero_not_as_perfect() -> None:
    result = evaluate(StubPredictor(answers=[0.9]), [episode("a", True)], 1.0)

    assert result.final_macro_f1 == pytest.approx(0.5)  # F1 1.0 for success, 0.0 for failure
