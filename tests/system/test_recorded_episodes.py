"""End to end on real recorded episodes: train, then watch held-out episodes frame by frame.

The episodes in tests/data were recorded in the simulator by the scripted expert (joint data
only, 4 successes and 4 failures).
"""

import json
from pathlib import Path

import pytest

from success_monitor.cli import main
from success_monitor.episodes import load_episodes
from success_monitor.monitor import LiveMonitor
from success_monitor.scoreboard import Scoreboard
from success_monitor.training import train_predictor

pytestmark = pytest.mark.system

DATA = Path(__file__).parent.parent / "data"


def test_watching_held_out_episodes_ends_with_the_simulators_outcome() -> None:
    episodes = load_episodes(DATA)
    held_out = [e for e in episodes if e.name in {"episode_000", "episode_003"}]
    predictor = train_predictor([e for e in episodes if e not in held_out], 1.0, seed=0)
    board = Scoreboard()

    for recorded in held_out:
        monitor = LiveMonitor(predictor, recorded.arm)
        predictions = [
            p
            for t, state in zip(recorded.times, recorded.states, strict=True)
            if (p := monitor.on_frame(t, state)) is not None
        ]
        verdict = monitor.finish(recorded.success)
        board = board.record(verdict)

        assert len(predictions) == int(recorded.times[-1])  # one per whole second
        assert all(0.0 <= p.probability <= 1.0 for p in predictions)
        assert verdict.actual_success == recorded.success

    assert (board.episodes, board.robot_successes) == (2, 1)


def test_the_training_command_runs_on_real_episodes(tmp_path: Path) -> None:
    report = tmp_path / "report.json"

    assert main([str(DATA), "--out", str(tmp_path / "m.joblib"), "--report", str(report)]) == 0
    written = json.loads(report.read_text())
    assert len(written["train_episodes"]) + len(written["test_episodes"]) == 8
