import numpy as np
import pytest
from builders import FakeModel

from success_monitor.predictor import BaseRatePredictor, SklearnPredictor

pytestmark = pytest.mark.unit


def test_the_base_rate_predictor_says_the_training_success_rate_for_any_episode() -> None:
    predictor = BaseRatePredictor.fit([True, True, False, True])

    assert predictor.probability(np.zeros(66)) == pytest.approx(0.75)
    assert predictor.probability(np.ones(66)) == pytest.approx(0.75)


def test_the_base_rate_cannot_be_learned_from_no_labels() -> None:
    with pytest.raises(ValueError, match="no labels"):
        BaseRatePredictor.fit([])


def test_a_scikit_learn_model_gives_the_probability_of_success() -> None:
    predictor = SklearnPredictor(FakeModel(classes_=[False, True], probabilities=[0.3, 0.7]))

    assert predictor.probability(np.zeros(66)) == pytest.approx(0.7)


def test_the_success_column_is_found_by_its_class_not_by_its_position() -> None:
    predictor = SklearnPredictor(FakeModel(classes_=[True, False], probabilities=[0.7, 0.3]))

    assert predictor.probability(np.zeros(66)) == pytest.approx(0.7)
