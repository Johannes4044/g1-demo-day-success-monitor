# Working log

Why things are the way they are, one entry per decision.

- **27 Nov 2026.** Start. The library knows nothing about the simulator: it takes a time and
  31 joint values per frame. That keeps every test fast and GPU-free, and lets the same code
  watch a live simulation, a recorded episode or, later, the real robot.
- **Arm as an enum.** With a plain string, `arm_columns("up")` quietly returned the right
  arm's columns. `Arm("up")` raises instead, at the point where the file is read.
- **One rule for where an episode is cut.** Training cuts recorded episodes with
  `prefix_ends`; the live monitor decides on its own, frame by frame, when a prediction is
  due. If the two disagreed, the model would be judged on inputs it never saw in training
  (training/serving skew). A Hypothesis test runs both on random episodes and demands the same
  feature rows. On its first run it found a case: an episode that ends exactly on a cut was
  judged twice, once live and once in `finish`. `finish` now reuses that answer.
- **Floating-point time.** `3 * 0.1` is `0.30000000000000004`. Comparing cut times exactly
  skipped the frame at 0.3 s; both sides now compare with `TIME_TOLERANCE_S`.
- **Mutation testing** (`uv run mutmut run`, 529 mutants): first run, 82 survived. Each
  real gap got a test: the split and the forest were not checked for reproducibility, the
  scoring could have read the wrong prefix, float32 files could have stayed float32, and
  the command line's defaults were untested. After that, 465 killed and 60 survived. The rest
  are equivalent or not worth a test: error-message text the tests match by substring,
  `>=` against `>` across a 1e-9 s tolerance, numpy defaults (`side="left"`, `astype(None)`
  is float64), forest sizes, help strings, and file names that only differ in case
  (macOS file systems ignore case).
- **Works on my machine.** The system tests passed locally and failed in CI: `.gitignore`'s
  `data/` also matched `tests/data/`, so the recorded episodes were never committed. Anchored
  rules (`/data/`) fix it. A clean CI checkout is the only place this shows.
