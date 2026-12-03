# g1-demo-day-success-monitor

Watches a G1 humanoid's joints while it tries to put an object into a tray, and says once a
second how likely it is that the attempt will succeed. At the end it compares its guess with
what the simulator says happened.

## What it does

```
simulator / recording --(t, 31 joint values)--> LiveMonitor --> Prediction (t, probability)
                                                     |                 once per second
                                     true outcome --> finish() --> Verdict --> Scoreboard
```

- The monitor only sees what a real robot also has: its joint positions. It never sees a
  camera image or where the object is.
- The model is trained on the **first seconds** of recorded episodes (1 s, 2 s, ... and the
  whole episode), each labelled with how that episode ended. So it answers "how likely is
  success, given what happened so far?" at every moment.
- The library imports no simulator. The same code watches a live MuJoCo run, a recorded
  episode or, later, the real robot, and every test runs in seconds without a GPU.

## Layout

| | |
|---|---|
| `src/success_monitor/frame.py` | `Frame`, `FrameBuffer`: validation of incoming data (31 finite values, time moves forward) |
| `arm.py` | `Arm`: which arm does the task, and its columns in the state vector |
| `features.py` | `prefix_features`: one row of 66 numbers per prefix; `prefix_ends`: where episodes are cut |
| `predictor.py` | `Predictor` protocol; `BaseRatePredictor` (the benchmark); `SklearnPredictor` |
| `smoothing.py` | exponential smoothing of the on-screen probability |
| `verdict.py`, `scoreboard.py` | the final guess next to the truth; the running tally |
| `monitor.py` | `LiveMonitor`: frames in, a `Prediction` once per second, a `Verdict` at the end |
| `episodes.py` | read recorded episodes (`.npz` + `.json`) |
| `training.py`, `cli.py` | prefix dataset, split by episode, random forest, evaluation; `train-success-monitor` |
| `tests/unit`, `tests/integration`, `tests/system` | 57 / 13 / 2 tests |
| `tests/data` | 8 real recorded episodes (joint data only) for the system tests |
| `demo/` | the demo-day screen: not part of the library, see `demo/README.md` |
| `NOTES.md` | why things are the way they are, including what the tests found |

## Run the checks

```bash
uv sync
uv run ruff format --check . && uv run ruff check .   # style and lint
uv run mypy                                           # strict typing of src and tests
uv run pytest                                         # all tests, branch coverage (CI fails below 95 %)
uv run pytest -m unit --no-cov                        # the fast loop while editing
uv run mutmut run && uv run mutmut results            # mutation testing (about 3 minutes)
```

## How it was built

`git log --reverse --oneline` reads as the steps:

- `test:` adds one failing test (red). When the code under test does not exist yet, the
  commit also adds an empty skeleton that raises `NotImplementedError`, so the test fails on
  its assertion and not on an import error.
- `feat:` makes it pass with the simplest code (green). Several start with "fake it": a
  constant that the next test forces into the real rule (`judge`, `arm_columns`, `smooth`).
- `refactor:` removes one named smell with all tests green: magic numbers, a string where
  an enum belongs, duplicated code, a long method.
- `test: ... (mutation testing)` and `test: pin ...` are tests that pass when added. They
  pin existing behaviour or kill a mutant.

A helper refused every commit whose tests did not fail (for `test:`) or pass (for `feat:` and
`refactor:`). Three bugs were found by tests rather than by reading: floating-point drift in
the cut times, an episode ending exactly on a cut being judged twice (found by a Hypothesis
property), and a retrained model that differs in the last bit because the forest sums its
trees in parallel. Each is in `NOTES.md`.

### Concepts and where to find them

| | |
|---|---|
| Test pyramid | 57 unit (pure logic), 13 integration (files in `tmp_path`, a real scikit-learn model), 2 system (real episodes end to end) |
| Stub, fake, mock | `StubPredictor` (canned answers), `FakeModel` (a working stand-in for scikit-learn), `Mock(spec=...)` counting calls in `test_monitor.py` |
| Property-based tests | `test_monitor.py` (no training/serving skew), `test_training.py` (no episode in train and test), smoothing, scoreboard, features |
| Dependency injection | `LiveMonitor` takes any `Predictor`; `judge` takes its threshold |
| Validation at a trust boundary | `Frame`, `FrameBuffer`, `RecordedEpisode` |
| Data leakage | `split_by_episode`: rows of one episode never land on both sides |
| Coverage vs. mutation testing | 100 % branch coverage; mutation testing still found 6 real gaps |

## Train

```bash
uv run train-success-monitor path/to/episodes --out models/predictor.joblib --report models/report.json
```

Holds out a fifth of the episodes (by episode, seed 0), trains a random forest on the rest
and scores both the forest and the base-rate benchmark on the held-out episodes, per second
and on whole episodes.

On 400 episodes of the scripted expert (`g1-datasets/place_perturbed_400`, 80 held out):

| | 1 s | 5 s | 9 s | 13 s | whole episode (macro F1) |
|---|---|---|---|---|---|
| random forest | 0.75 | 0.76 | 0.90 | 0.92 | 0.95 |
| base rate (always "success") | 0.75 | 0.75 | 0.75 | 0.62 | 0.43 |

The scripted expert's failures are easy to see in its joints: it gives up and moves
differently. The fine-tuned VLA fails differently. The numbers that matter for the demo come
from 200 VLA episodes (seeds 300000-300199, 90 successes), still to be trained.
