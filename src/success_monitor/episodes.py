"""Recorded episodes: a .npz with the joint data and a .json with what happened."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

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

    def __post_init__(self) -> None:
        """Check the arrays once, so code using an episode does not have to."""
        if len(self.times) == 0:
            raise ValueError(f"{self.name}: has no frames")
        if len(self.states) != len(self.times):
            raise ValueError(
                f"{self.name}: {len(self.states)} states but {len(self.times)} timestamps"
            )


def load_episode(npz_path: Path) -> RecordedEpisode:
    """Read `episode_000.npz` and the `episode_000.json` next to it."""
    meta = json.loads(npz_path.with_suffix(".json").read_text())
    with np.load(npz_path) as data:
        states = data["observation.state"].astype(np.float64)
        times = data["timestamp"].astype(np.float64)
    return RecordedEpisode(
        name=npz_path.stem,
        times=times,
        states=states,
        arm=Arm(meta["episode"]["arm"]),
        success=bool(meta["outcome"]["success"]),
    )


def load_episodes(directory: Path) -> list[RecordedEpisode]:
    """Every episode in `directory`, in name order."""
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no *.npz episodes in {directory}")
    return [load_episode(path) for path in paths]
