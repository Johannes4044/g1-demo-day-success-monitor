import json
from pathlib import Path

import pytest
from builders import states, times, write_episode

from success_monitor.cli import main
from success_monitor.predictor import SklearnPredictor

pytestmark = pytest.mark.integration


def test_training_writes_a_model_and_a_report_of_held_out_episodes(tmp_path: Path) -> None:
    data = tmp_path / "episodes"
    data.mkdir()
    for i in range(10):
        success = i % 2 == 0
        write_episode(
            data, f"episode_{i:03d}", states(75, float(success)), times(75), "left", success
        )
    model, report = tmp_path / "predictor.joblib", tmp_path / "report.json"

    exit_code = main([str(data), "--out", str(model), "--report", str(report)])

    assert exit_code == 0
    SklearnPredictor.load(model)
    written = json.loads(report.read_text())
    assert sorted(written["train_episodes"] + written["test_episodes"]) == [
        f"episode_{i:03d}" for i in range(10)
    ]
    assert written["model"]["final_accuracy"] == 1.0
    assert set(written["base_rate"]) == {"accuracy_by_second", "final_accuracy", "final_macro_f1"}
