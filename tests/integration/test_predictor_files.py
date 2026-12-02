from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from success_monitor.predictor import SklearnPredictor

pytestmark = pytest.mark.integration


def test_a_saved_predictor_loads_and_answers_the_same(tmp_path: Path) -> None:
    rows = np.random.default_rng(0).normal(size=(40, 66))
    labels = rows[:, 0] > 0
    predictor = SklearnPredictor(LogisticRegression().fit(rows, labels))
    path = tmp_path / "predictor.joblib"

    predictor.save(path)
    loaded = SklearnPredictor.load(path)

    for row in rows[:5]:
        assert loaded.probability(row) == pytest.approx(predictor.probability(row))
