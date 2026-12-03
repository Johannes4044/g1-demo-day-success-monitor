import json
from pathlib import Path

import pytest
from builders import states, times, write_episode

from success_monitor.cli import main
from success_monitor.predictor import SklearnPredictor

pytestmark = pytest.mark.integration


def ten_episodes(directory: Path) -> Path:
    data = directory / "episodes"
    data.mkdir()
    for i in range(10):
        success = i % 2 == 0
        write_episode(
            data, f"episode_{i:03d}", states(75, float(success)), times(75), "left", success
        )
    return data


def test_training_writes_a_model_and_a_report_of_held_out_episodes(tmp_path: Path) -> None:
    data = ten_episodes(tmp_path)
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


def test_without_options_the_model_goes_to_models_and_a_fifth_is_held_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = ten_episodes(tmp_path)
    monkeypatch.chdir(tmp_path)

    assert main([str(data)]) == 0

    report = json.loads((tmp_path / "models" / "report.json").read_text())
    assert (tmp_path / "models" / "predictor.joblib").exists()
    assert len(report["test_episodes"]) == 2
    assert (report["seed"], report["interval_s"], report["data"]) == (0, 1.0, str(data))
    assert "8 training and 2 test episodes" in capsys.readouterr().out


def test_the_same_seed_gives_the_same_held_out_episodes(tmp_path: Path) -> None:
    data = ten_episodes(tmp_path)
    reports = []
    for run in ["a", "b"]:
        report = tmp_path / run / "deeper" / "report.json"  # folders that do not exist yet
        main([str(data), "--out", str(tmp_path / run / "m.joblib"), "--report", str(report)])
        reports.append(json.loads(report.read_text())["test_episodes"])

    assert reports[0] == reports[1]
