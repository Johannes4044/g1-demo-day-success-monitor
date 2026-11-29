"""Turn the first seconds of an episode into one row of numbers a model can learn from."""


def arm_columns(arm: str) -> list[int]:
    """State columns of the arm and hand that do the task."""
    raise NotImplementedError
