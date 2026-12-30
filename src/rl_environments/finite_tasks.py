"""Two deterministic tasks for finite-state learning and conformance studies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskObservation:
    """The complete decision-relevant state and remaining transition budget."""

    state: str
    remaining: int


@dataclass(frozen=True)
class TaskStepResult:
    observation: TaskObservation
    reward: float
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class TaskSnapshot:
    """Privileged immutable simulator state; these tasks have no RNG state."""

    version: str
    task: str
    time_limit: int
    state: str
    elapsed: int
    ended: bool


class FiniteTaskEnv:
    """Native finite tasks with exact transition rules and terminal priority.

    ``chain``: action 1 advances start -> middle -> goal, while action 0
    stays at start or sends middle back to start. ``switch``: action 0 toggles
    off/on; action 1 is legal only when on and reaches goal. Reaching goal earns
    one reward and terminates, including on the last allowed transition. Other
    transitions earn zero; exhausting the limit then truncates.

    Reset accepts an integer seed for interface consistency. Dynamics are
    deterministic, so seed values do not alter observations or transitions.
    """

    def __init__(self, task: str = "chain", time_limit: int = 4) -> None:
        if task not in ("chain", "switch"):
            raise ValueError("task must be 'chain' or 'switch'")
        if type(time_limit) is not int or time_limit < 1:
            raise ValueError("time_limit must be an integer >= 1")
        self.task = task
        self.time_limit = time_limit
        self.version = f"{task}/v1"
        self._state = self._initial_state()
        self._elapsed = 0
        self._ended = False
        self._initialized = False

    def _initial_state(self) -> str:
        return "start" if self.task == "chain" else "off"

    def _observation(self) -> TaskObservation:
        return TaskObservation(self._state, self.time_limit - self._elapsed)

    def reset(self, seed: int) -> TaskObservation:
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self._state = self._initial_state()
        self._elapsed = 0
        self._ended = False
        self._initialized = True
        return self._observation()

    def action_mask(self) -> tuple[bool, bool]:
        if not self._initialized or self._ended:
            return (False, False)
        return (True, self.task == "chain" or self._state == "on")

    def step(self, action: int) -> TaskStepResult:
        if type(action) is not int or action not in (0, 1):
            raise ValueError("action must be integer 0 or 1")
        if not self._initialized or self._ended:
            raise RuntimeError("reset is required before stepping a new episode")
        if not self.action_mask()[action]:
            raise ValueError("action is masked in this state")
        if self.task == "chain":
            next_state = ("middle" if self._state == "start" else "goal") if action == 1 else "start"
        elif action == 0:
            next_state = "on" if self._state == "off" else "off"
        else:
            next_state = "goal"
        self._state = next_state
        self._elapsed += 1
        terminated = next_state == "goal"
        truncated = not terminated and self._elapsed == self.time_limit
        self._ended = terminated or truncated
        return TaskStepResult(self._observation(), float(terminated), terminated, truncated)

    def snapshot(self) -> TaskSnapshot:
        if not self._initialized:
            raise RuntimeError("reset is required before taking a snapshot")
        return TaskSnapshot(self.version, self.task, self.time_limit, self._state, self._elapsed, self._ended)

    def restore(self, snapshot: TaskSnapshot) -> TaskObservation:
        """Reject inconsistent/unreachable state before replacing current state."""
        if not isinstance(snapshot, TaskSnapshot):
            raise ValueError("expected a TaskSnapshot")
        if type(snapshot.time_limit) is not int or type(snapshot.task) is not str or type(snapshot.version) is not str:
            raise ValueError("invalid snapshot configuration types")
        if (snapshot.version, snapshot.task, snapshot.time_limit) != (self.version, self.task, self.time_limit):
            raise ValueError("snapshot version/configuration mismatch")
        if type(snapshot.elapsed) is not int or not 0 <= snapshot.elapsed <= self.time_limit:
            raise ValueError("invalid snapshot clock")
        if type(snapshot.ended) is not bool:
            raise ValueError("invalid snapshot end flag")
        allowed = ("start", "middle", "goal") if self.task == "chain" else ("off", "on", "goal")
        if snapshot.state not in allowed:
            raise ValueError("invalid snapshot state")
        if snapshot.elapsed == 0 and snapshot.state != self._initial_state():
            raise ValueError("initial snapshot state is inconsistent")
        if snapshot.state == "goal" and snapshot.elapsed < 2:
            raise ValueError("goal cannot be reached before two transitions")
        if self.task == "switch":
            if snapshot.state == "on" and snapshot.elapsed % 2 != 1:
                raise ValueError("on state requires an odd clock")
            if snapshot.state in ("off", "goal") and snapshot.elapsed % 2 != 0:
                raise ValueError("off/goal state requires an even clock")
        ended = snapshot.state == "goal" or snapshot.elapsed == self.time_limit
        if snapshot.ended != ended:
            raise ValueError("snapshot end flag disagrees with state/clock")
        self._state = snapshot.state
        self._elapsed = snapshot.elapsed
        self._ended = snapshot.ended
        self._initialized = True
        return self._observation()
