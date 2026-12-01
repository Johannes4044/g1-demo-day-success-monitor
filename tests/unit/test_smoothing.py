import pytest

from success_monitor.smoothing import smooth

pytestmark = pytest.mark.unit


def test_the_first_value_passes_through_unchanged() -> None:
    assert smooth(previous=None, new=0.7, weight=0.5) == pytest.approx(0.7)
