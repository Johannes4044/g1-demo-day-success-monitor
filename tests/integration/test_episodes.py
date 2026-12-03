from pathlib import Path

import numpy as np
import pytest
from builders import states, times, write_episode

from success_monitor.arm import Arm
from success_monitor.episodes import load_episode, load_episodes

pytestmark = pytest.mark.integration


def test_an_episode_is_read_from_its_npz_and_json(tmp_path: Path) -> None:
    npz = write_episode(tmp_path, "episode_007", states(40, 0.5), times(40), "right", False)

    episode = load_episode(npz)

    assert episode.name == "episode_007"
    assert episode.states.shape == (40, 31)
    assert episode.times[-1] == pytest.approx(39 / 30)
    assert episode.arm is Arm.RIGHT
    assert episode.success is False


def test_an_episode_whose_states_and_times_differ_in_length_is_rejected(tmp_path: Path) -> None:
    npz = write_episode(tmp_path, "episode_000", states(40), times(39))

    with pytest.raises(ValueError, match="40 states but 39 timestamps"):
        load_episode(npz)


def test_an_episode_without_frames_is_rejected(tmp_path: Path) -> None:
    npz = write_episode(tmp_path, "episode_000", states(0), times(0))

    with pytest.raises(ValueError, match="no frames"):
        load_episode(npz)


def test_every_episode_in_a_directory_is_read_in_name_order(tmp_path: Path) -> None:
    for name in ["episode_002", "episode_000", "episode_001"]:
        write_episode(tmp_path, name, states(5), times(5))

    episodes = load_episodes(tmp_path)

    assert [e.name for e in episodes] == ["episode_000", "episode_001", "episode_002"]


def test_a_directory_without_episodes_is_an_error_not_an_empty_list(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"no \*\.npz"):
        load_episodes(tmp_path)


def test_float32_recordings_are_read_as_float64(tmp_path: Path) -> None:
    npz = write_episode(
        tmp_path, "episode_000", states(5).astype(np.float32), times(5).astype(np.float32)
    )

    episode = load_episode(npz)

    assert episode.states.dtype == np.float64
    assert episode.times.dtype == np.float64
