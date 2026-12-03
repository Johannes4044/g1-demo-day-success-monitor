"""Live mode: the simulator runs a policy on the tray task, LiveMonitor watches its joints.

Needs g1-datagen's `g1` package (simulator, tasks) on the path, and for the default policy
the VLA wrapper `vla_policy.py` and a GPU. See demo/README.md.
"""

from __future__ import annotations

import dataclasses
import math
import time

import mujoco
from g1.data.randomise import RandomisationConfig
from g1.data.runner import TaskWorld
from g1.policy.layout import observation
from g1.policy.rollout import EpisodeHook, load_policy
from server import (
    BIG,
    SMALL,
    VERDICT_PAUSE_S,
    Broadcaster,
    compose,
    publish_frame,
    publish_verdict,
)

from success_monitor.arm import Arm
from success_monitor.monitor import LiveMonitor
from success_monitor.predictor import SklearnPredictor
from success_monitor.scoreboard import Scoreboard

TASK = "place"
SCENE = "tabletop_trays"
SMALL_VIEWS = (("CHEST d455 · VLA input", "d455_rgb"), ("HEAD d435i", "d435i_rgb"),
               ("SIDE · external", "third_person"))


class Remembering:
    """Wraps a policy and keeps the episode's task spec, which the runner hands to attach()."""

    def __init__(self, policy) -> None:
        self.policy, self.spec = policy, None

    def reset(self, seed: int) -> None:
        self.policy.reset(seed)

    def act(self, obs):
        return self.policy.act(obs)

    def attach(self, scene, spec) -> None:
        self.spec = spec
        if callable(getattr(self.policy, "attach", None)):
            self.policy.attach(scene, spec)

    def __getattr__(self, name):  # phase, done, info: whatever the runner asks the policy
        return getattr(self.policy, name)


class Screen(EpisodeHook):
    """Runs inside the rollout: renders the views, feeds the monitor, keeps wall-clock pace."""

    def __init__(self, broadcaster: Broadcaster, predictor: SklearnPredictor,
                 policy: Remembering, policy_name: str) -> None:
        self.broadcaster, self.predictor, self.policy = broadcaster, predictor, policy
        self.policy_name = policy_name
        self.board = Scoreboard()
        self.big = self.small = None
        self.front = mujoco.MjvCamera()

    def begin(self, episode: int, sim) -> None:
        if self.big is None:  # a renderer belongs to the thread that made it: this one
            self.big = mujoco.Renderer(sim.m, BIG[1], BIG[0])
            self.small = mujoco.Renderer(sim.m, SMALL[1], SMALL[0])
        spec = self.policy.spec
        self.arm = Arm(spec.arm)
        self.monitor = LiveMonitor(self.predictor, self.arm)
        self.t0, self.wall0, self.index = float(sim.d.time), time.monotonic(), 0
        self._aim_front_camera(sim)
        self.broadcaster.event("episode", mode="live", source=f"seed {spec.seed}",
                               instruction=spec.instruction, arm=spec.arm, policy=self.policy_name,
                               scoreboard=dataclasses.asdict(self.board))

    def frame(self, sim) -> bool:
        self.index += 1
        state = sim.state()
        t = state.t - self.t0
        publish_frame(self.broadcaster, self.monitor, self.arm, self.index, t, observation(state))
        if self.index % 2 == 0:
            self.broadcaster.frame(compose(self._views(sim)))
        time.sleep(max(0.0, self.wall0 + t - time.monotonic()))  # never faster than real time
        return True

    def _views(self, sim) -> list:
        with sim.lock:
            self.big.update_scene(sim.d, camera=self.front)
        views = [("FRONT · external, the robot does not see this", self.big.render().copy())]
        for label, camera in SMALL_VIEWS:
            with sim.lock:
                self.small.update_scene(sim.d, camera=camera)
            views.append((label, self.small.render().copy()))
        return views

    def _aim_front_camera(self, sim) -> None:
        # Facing the robot across the table, whatever base pose the layout drew.
        pelvis = sim.m.body("pelvis").id
        x, y, _ = sim.d.xpos[pelvis]
        heading = sim.d.xmat[pelvis].reshape(3, 3)[:, 0]
        yaw = math.degrees(math.atan2(heading[1], heading[0]))
        self.front.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.front.lookat[:] = [x + 0.35 * heading[0], y + 0.35 * heading[1], 0.95]
        self.front.distance, self.front.azimuth, self.front.elevation = 2.6, yaw + 180.0, -18.0


def run_live(broadcaster: Broadcaster, predictor: SklearnPredictor, policy_spec: str,
             first_seed: int) -> None:
    """Episode after episode, from `first_seed` on, until stopped."""
    world = TaskWorld(SCENE)
    policy = Remembering(load_policy(policy_spec))
    screen = Screen(broadcaster, predictor, policy, policy_spec)
    seed = first_seed
    while True:
        result = world.run_episode(policy, TASK, seed, cameras=["d455_rgb"], hooks=[screen],
                                   cfg=RandomisationConfig.parse("all"), stop_when_done=False,
                                   record_images=False)
        screen.board = publish_verdict(broadcaster, screen.monitor, screen.board,
                                       result.outcome.success, result.outcome.reason)
        time.sleep(VERDICT_PAUSE_S)
        seed += 1
