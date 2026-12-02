"""What turns the features of a prefix into a success probability."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import joblib

from success_monitor.frame import FloatArray


class Predictor(Protocol):
    """Anything with this method can drive a LiveMonitor."""

    def probability(self, features: FloatArray) -> float:
        """How likely the episode is to succeed, between 0 and 1."""
        ...


@dataclass(frozen=True)
class BaseRatePredictor:
    """The benchmark: always the share of successful episodes seen in training."""

    success_rate: float

    @classmethod
    def fit(cls, labels: Sequence[bool]) -> "BaseRatePredictor":
        """Learn the success rate from training labels."""
        if not labels:
            raise ValueError("no labels to learn a success rate from")
        return cls(sum(labels) / len(labels))

    def probability(self, features: FloatArray) -> float:
        """The same answer for every episode."""
        return self.success_rate


class SklearnPredictor:
    """A trained scikit-learn classifier whose classes are True (success) and False."""

    def __init__(self, model: Any) -> None:
        """Wrap a fitted model with `classes_` and `predict_proba`."""
        self._model = model

    def probability(self, features: FloatArray) -> float:
        """The model's probability of the class True for one row of features."""
        success_column = list(self._model.classes_).index(True)
        return float(self._model.predict_proba(features.reshape(1, -1))[0, success_column])

    def save(self, path: Path) -> None:
        """Write the model to a file."""
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path: Path) -> "SklearnPredictor":
        """Read a model written by `save`.

        Loading runs pickled code: only load files this project wrote, never downloaded ones.
        """
        return cls(joblib.load(path))
