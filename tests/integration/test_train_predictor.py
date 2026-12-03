import numpy as np
import pytest
from builders import episode

from success_monitor.episodes import RecordedEpisode
from success_monitor.features import prefix_features
from success_monitor.frame import FloatArray
from success_monitor.training import train_predictor

pytestmark = pytest.mark.integration


def test_a_forest_learns_to_tell_apart_episodes_that_differ_in_their_joints() -> None:
    # successes hold every joint at 1.0, failures at 0.0
    episodes = [episode(f"s{i}", True, 1.0) for i in range(6)]
    episodes += [episode(f"f{i}", False, 0.0) for i in range(6)]

    predictor = train_predictor(episodes, interval=1.0, seed=0)

    assert predictor.probability(whole(episode("new_s", True, 1.0))) > 0.9
    assert predictor.probability(whole(episode("new_f", False, 0.0))) < 0.1


def test_training_needs_both_successes_and_failures() -> None:
    with pytest.raises(ValueError, match="both"):
        train_predictor([episode("a", True), episode("b", True)], interval=1.0, seed=0)


def whole(recorded: RecordedEpisode) -> FloatArray:
    return prefix_features(recorded.times, recorded.states, recorded.arm)


def test_the_same_seed_trains_the_same_model() -> None:
    rng = np.random.default_rng(0)
    episodes = [episode(f"e{i}", bool(i % 2), float(rng.normal())) for i in range(10)]
    probe = whole(episode("probe", True, 0.3))

    first = train_predictor(episodes, 1.0, seed=3).probability(probe)
    second = train_predictor(episodes, 1.0, seed=3).probability(probe)

    # the forest averages its trees in parallel, in any order: equal up to rounding
    assert first == pytest.approx(second, abs=1e-12)
