"""Recorded episodes: a .npz with the joint data and a .json with what happened."""

from dataclasses import dataclass
from pathlib import Path

from success_monitor.arm import Arm
from success_monitor.frame import FloatArray


@dataclass(frozen=True)
class RecordedEpisode:
    """What the monitor needs from a recorded episode, plus its true outcome."""

    name: str
    times: FloatArray
    states: FloatArray
    arm: Arm
    success: bool


def load_episode(npz_path: Path) -> RecordedEpisode:
    """Read `episode_000.npz` and the `episode_000.json` next to it."""
    raise NotImplementedError
