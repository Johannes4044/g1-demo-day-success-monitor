"""Turn the first seconds of an episode into one row of numbers a model can learn from."""


def arm_columns(arm: str) -> list[int]:
    """State columns of the arm and hand that do the task."""
    return [0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 17, 18, 19]
