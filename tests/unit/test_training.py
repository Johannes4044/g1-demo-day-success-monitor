import pytest
from builders import episode
from hypothesis import given
from hypothesis import strategies as st

from success_monitor.training import prefix_dataset, split_by_episode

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
