from pathlib import Path

import pytest
from builders import states, times, write_episode

from success_monitor.arm import Arm
from success_monitor.episodes import load_episode

pytestmark = pytest.mark.integration


def test_an_episode_is_read_from_its_npz_and_json(tmp_path: Path) -> None:
    npz = write_episode(tmp_path, "episode_007", states(40, 0.5), times(40), "right", False)

    episode = load_episode(npz)

    assert episode.name == "episode_007"
    assert episode.states.shape == (40, 31)
    assert episode.times[-1] == pytest.approx(39 / 30)
    assert episode.arm is Arm.RIGHT
    assert episode.success is False
