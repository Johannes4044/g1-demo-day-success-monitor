import numpy as np
import pytest

from success_monitor.predictor import BaseRatePredictor

pytestmark = pytest.mark.unit


def test_the_base_rate_predictor_says_the_training_success_rate_for_any_episode() -> None:
    predictor = BaseRatePredictor.fit([True, True, False, True])

    assert predictor.probability(np.zeros(66)) == pytest.approx(0.75)
    assert predictor.probability(np.ones(66)) == pytest.approx(0.75)


def test_the_base_rate_cannot_be_learned_from_no_labels() -> None:
    with pytest.raises(ValueError, match="no labels"):
        BaseRatePredictor.fit([])
