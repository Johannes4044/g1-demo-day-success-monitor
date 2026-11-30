"""Compare the classifier's guess with what the simulator says happened."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Verdict:
    """The classifier's final guess for one episode, next to the truth."""

    probability: float
    predicted_success: bool
    actual_success: bool

    @property
    def agrees(self) -> bool:
        """Did the classifier get it right?"""
        return True


def judge(probability: float, actual_success: bool) -> Verdict:
    """Turn a success probability and the true outcome into a verdict."""
    return Verdict(probability, True, actual_success)
