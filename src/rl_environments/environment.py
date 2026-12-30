"""Versioned finite environment with an early decision and delayed stochastic reward.

This native protocol intentionally has no Gymnasium dependency. A consumer can
wrap it in another interface without moving trainer logic into this package.
"""

from dataclasses import dataclass
import math
import random
from typing import Protocol


@dataclass(frozen=True)
class Observation:
    """Public clock only; choice, random state and future reward stay private."""

    step: int
    remaining: int


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    reward: float
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class Snapshot:
    """Privileged branch state; never use this payload as a policy observation."""

    version: str
    horizon: int
    success_probabilities: tuple[float, float]
    time_limit: int | None
    step: int
    choice: int | None
    ended: bool
    rng_state: tuple


class Environment(Protocol):
    """Contract consumed by the bounded conformance suite and Lab study."""

    horizon: int
    time_limit: int | None
    success_probabilities: tuple[float, float]

    def reset(self, seed: int) -> Observation: ...
    def step(self, action: int) -> StepResult: ...
    def snapshot(self) -> Snapshot: ...
    def restore(self, snapshot: Snapshot) -> Observation: ...
    def action_mask(self) -> tuple[bool, bool]: ...
    def oracle_value(self, action: int) -> float: ...


def _integer(value: object, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _action(action: object) -> int:
    if type(action) is not int or action not in (0, 1):
        raise ValueError("action must be integer 0 or 1")
    return action


def _validate_rng_state(state):
    if type(state) is not tuple or len(state) != 3:
        raise ValueError("invalid RNG state shape")
    version, words, gaussian = state
    if type(version) is not int or version != 3:
        raise ValueError("unsupported RNG state version")
    if type(words) is not tuple or len(words) != 625:
        raise ValueError("invalid RNG state word count or shape")
    if any(type(word) is not int or not 0 <= word < 2**32 for word in words[:-1]):
        raise ValueError("invalid RNG state word")
    if type(words[-1]) is not int or not 0 <= words[-1] <= 624:
        raise ValueError("invalid RNG state index")
    if gaussian is not None and (type(gaussian) is not float or not math.isfinite(gaussian)):
        raise ValueError("invalid cached Gaussian")
    # The refresh uses only the high bit of the first word. The cursor
    # locates the next draw and contributes no state bits.
    if not (words[0] & 0x80000000 or any(words[1:-1])):
        raise ValueError("invalid snapshot random state: all-zero generator")


class DelayedChoiceEnv:
    """Only the first action changes terminal success probability.

    Every episode contains ``horizon`` actions. Later actions are distractors:
    they do not change reward probability or consume randomness. A completed
    episode returns a Bernoulli reward using one local ``random.Random`` draw.
    A time limit strictly before the horizon truncates with zero reward. At
    equality the underlying task terminates; it is not a truncation.

    Reset is required before step/snapshot. After either end flag, step raises
    RuntimeError. Snapshots include random state, support branching under common
    randomness, and can be restored into identically configured instances.
    """

    version = "delayed-choice/v1"

    def __init__(
        self,
        horizon: int = 4,
        success_probabilities: tuple[float, float] = (0.2, 0.8),
        time_limit: int | None = None,
    ) -> None:
        self.horizon = _integer(horizon, "horizon", 2)
        if time_limit is not None:
            time_limit = _integer(time_limit, "time_limit", 1)
        self.time_limit = time_limit
        if len(success_probabilities) != 2:
            raise ValueError("success_probabilities requires two values")
        values = tuple(float(p) for p in success_probabilities)
        if any(not math.isfinite(p) or not 0.0 <= p <= 1.0 for p in values):
            raise ValueError("success probabilities must be finite and in [0, 1]")
        self.success_probabilities = values
        self._rng = random.Random()
        self._step = 0
        self._choice = None
        self._ended = False
        self._initialized = False

    def _observation(self) -> Observation:
        return Observation(self._step, self.horizon - self._step)

    def reset(self, seed: int) -> Observation:
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self._rng.seed(seed)
        self._step = 0
        self._choice = None
        self._ended = False
        self._initialized = True
        return self._observation()

    def action_mask(self) -> tuple[bool, bool]:
        enabled = self._initialized and not self._ended
        return (enabled, enabled)

    def step(self, action: int) -> StepResult:
        action = _action(action)
        if not self._initialized or self._ended:
            raise RuntimeError("reset is required before stepping a new episode")
        if self._step == 0:
            self._choice = action
        self._step += 1
        terminated = self._step == self.horizon
        truncated = not terminated and self.time_limit is not None and self._step >= self.time_limit
        self._ended = terminated or truncated
        reward = 0.0
        if terminated:
            reward = float(self._rng.random() < self.success_probabilities[self._choice])
        return StepResult(self._observation(), reward, terminated, truncated)

    def oracle_value(self, action: int) -> float:
        """Exact full-horizon return for an initial action; privileged baseline.

        A task truncated before its terminal step cannot earn reward, so both
        initial actions then have value zero. This is not a learned estimate.
        """
        action = _action(action)
        if self.time_limit is not None and self.time_limit < self.horizon:
            return 0.0
        return self.success_probabilities[action]

    def snapshot(self) -> Snapshot:
        if not self._initialized:
            raise RuntimeError("reset is required before taking a snapshot")
        return Snapshot(
            self.version, self.horizon, self.success_probabilities,
            self.time_limit, self._step, self._choice, self._ended,
            self._rng.getstate(),
        )

    def restore(self, snapshot: Snapshot) -> Observation:
        """Validate before replacing state, preserving the target on failure."""
        if not isinstance(snapshot, Snapshot):
            raise ValueError("expected a Snapshot")
        if (type(snapshot.version) is not str or type(snapshot.horizon) is not int
                or (snapshot.time_limit is not None and type(snapshot.time_limit) is not int)
                or type(snapshot.success_probabilities) is not tuple
                or any(type(value) is not float for value in snapshot.success_probabilities)):
            raise ValueError("invalid snapshot configuration types")
        config = (self.version, self.horizon, self.success_probabilities, self.time_limit)
        if (snapshot.version, snapshot.horizon, snapshot.success_probabilities, snapshot.time_limit) != config:
            raise ValueError("snapshot version/configuration mismatch")
        step = _integer(snapshot.step, "snapshot step", 0)
        last = min(self.horizon, self.time_limit or self.horizon)
        if step > last or type(snapshot.ended) is not bool:
            raise ValueError("invalid snapshot episode state")
        if snapshot.choice is not None:
            _action(snapshot.choice)
        if (step == 0) != (snapshot.choice is None) or snapshot.ended != (step == last):
            raise ValueError("inconsistent snapshot episode state")
        _validate_rng_state(snapshot.rng_state)
        # A separate RNG makes validation atomic, including malformed RNG state.
        candidate_rng = random.Random()
        try:
            candidate_rng.setstate(snapshot.rng_state)
        except (ValueError, TypeError, IndexError) as exc:
            raise ValueError("invalid snapshot random state") from exc
        self._rng = candidate_rng
        self._step = step
        self._choice = snapshot.choice
        self._ended = snapshot.ended
        self._initialized = True
        return self._observation()
