"""Small helpers that build test data by hand, without files or a simulator."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from success_monitor.arm import Arm
from success_monitor.episodes import RecordedEpisode
from success_monitor.frame import STATE_DIM, FloatArray, Frame


def frame(t: float, value: float = 0.0) -> Frame:
    """A frame at time t whose joints all hold `value`."""
    return Frame(t=t, state=np.full(STATE_DIM, value))


def states(n: int, value: float = 0.0) -> FloatArray:
    """n frames of joint values that all hold `value`."""
    return np.full((n, STATE_DIM), value)


def times(n: int, fps: float = 30.0) -> FloatArray:
    """The timestamps of n frames recorded at `fps`, starting at 0."""
    return np.arange(n) / fps


@dataclass
class StubPredictor:
    """A predictor with canned answers, given in order; the last one repeats."""

    answers: list[float] = field(default_factory=lambda: [0.5])
    calls: int = 0

    def probability(self, features: FloatArray) -> float:
        """The next canned answer."""
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        return answer


@dataclass
class RecordingPredictor:
    """A predictor that remembers every feature row it was shown."""

    seen: list[FloatArray] = field(default_factory=list)

    def probability(self, features: FloatArray) -> float:
        """Remember the row; always 0.5."""
        self.seen.append(features)
        return 0.5


def write_episode(
    directory: Path,
    name: str,
    joint_values: FloatArray,
    frame_times: FloatArray,
    arm: str = "left",
    success: bool = True,
) -> Path:
    """Write an episode in the simulator's format: name.npz and name.json."""
    npz = directory / f"{name}.npz"
    arrays: dict[str, Any] = {"observation.state": joint_values, "timestamp": frame_times}
    np.savez(npz, **arrays)
    meta = {"episode": {"arm": arm}, "outcome": {"success": success}}
    (directory / f"{name}.json").write_text(json.dumps(meta))
    return npz


@dataclass
class FakeModel:
    """Looks like a fitted scikit-learn classifier; answers with fixed class probabilities."""

    classes_: list[bool]
    probabilities: list[float]

    def predict_proba(self, rows: FloatArray) -> FloatArray:
        """The same probabilities for every row."""
        return np.tile(self.probabilities, (len(rows), 1))


def episode(name: str, success: bool, value: float = 0.0, frames: int = 75) -> RecordedEpisode:
    """A left-arm episode, 2.5 s at 30 fps by default, whose joints all hold `value`."""
    return RecordedEpisode(name, times(frames), states(frames, value), Arm.LEFT, success)
