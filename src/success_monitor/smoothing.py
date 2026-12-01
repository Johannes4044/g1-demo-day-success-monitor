"""Calm the live probability so the curve on screen does not jump with every prediction."""


def smooth(previous: float | None, new: float, weight: float) -> float:
    """Exponential smoothing: `new` counts `weight`, the history the rest."""
    if previous is None:
        return new
    return weight * new + (1 - weight) * previous
