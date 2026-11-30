"""The running tally for a session: how often the robot and the classifier were right."""

from dataclasses import dataclass

from success_monitor.verdict import Verdict


@dataclass(frozen=True)
class Scoreboard:
    """Counts over all episodes judged so far."""

    episodes: int = 0
    robot_successes: int = 0
    classifier_correct: int = 0

    def record(self, verdict: Verdict) -> "Scoreboard":
        """The scoreboard after one more episode; this one is left unchanged."""
        return Scoreboard(
            episodes=self.episodes + 1,
            robot_successes=self.robot_successes + verdict.actual_success,
            classifier_correct=self.classifier_correct + verdict.agrees,
        )
