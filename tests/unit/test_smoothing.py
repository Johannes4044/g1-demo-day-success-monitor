import pytest
from hypothesis import given
from hypothesis import strategies as st

from success_monitor.smoothing import smooth

pytestmark = pytest.mark.unit


def test_the_first_value_passes_through_unchanged() -> None:
    assert smooth(previous=None, new=0.7, weight=0.5) == pytest.approx(0.7)


def test_a_later_value_is_blended_with_the_history() -> None:
    assert smooth(previous=0.2, new=0.8, weight=0.25) == pytest.approx(0.35)


@given(
    values=st.lists(st.floats(0, 1), min_size=1, max_size=50),
    weight=st.floats(0, 1),
)
def test_smoothed_probabilities_stay_between_0_and_1(values: list[float], weight: float) -> None:
    smoothed = None
    for value in values:
        smoothed = smooth(smoothed, value, weight)
        assert 0.0 <= smoothed <= 1.0
