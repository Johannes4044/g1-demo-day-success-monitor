import pytest
from builders import episode

from success_monitor.training import prefix_dataset

pytestmark = pytest.mark.unit


def test_every_prefix_becomes_a_row_labelled_with_how_its_episode_ended() -> None:
    episodes = [episode("a", success=True), episode("b", success=False, frames=40)]

    rows, labels, names = prefix_dataset(episodes, interval=1.0)

    # a: cuts at 1 s, 2 s and its end (2.47 s); b: a cut at 1 s and its end (1.3 s)
    assert rows.shape == (5, 66)
    assert labels.tolist() == [True, True, True, False, False]
    assert names == ["a", "a", "a", "b", "b"]
