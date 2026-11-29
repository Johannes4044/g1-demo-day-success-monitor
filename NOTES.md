# Working log

Why things are the way they are, one entry per decision.

- **27 Nov 2026.** Start. The library knows nothing about the simulator: it takes a time and
  31 joint values per frame. That keeps every test fast and GPU-free, and lets the same code
  watch a live simulation, a recorded episode or, later, the real robot.
