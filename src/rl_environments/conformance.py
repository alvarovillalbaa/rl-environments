"""Bounded executable checks for the delayed-choice/v1 native contract.

Passing these finite probes does not establish correctness for every seed,
action sequence, adapter or environment. They deliberately include task-specific
observation and reward rules rather than claiming a universal RL certification.
"""

from dataclasses import asdict, dataclass
import random
from typing import Callable

from .environment import Environment, Observation, Snapshot, StepResult


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ConformanceReport:
    contract: str
    seeds: tuple[int, ...]
    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)

    def to_dict(self) -> dict:
        return {**asdict(self), "passed": self.passed}


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(detail)


def _rollout(env: Environment, action: int, bound: int) -> tuple[StepResult, ...]:
    results = []
    for _ in range(bound):
        result = env.step(action)
        _require(isinstance(result, StepResult), "step must return StepResult")
        results.append(result)
        if result.terminated or result.truncated:
            return tuple(results)
    raise AssertionError("episode exceeded the conformance step bound")


def run_conformance(
    factory: Callable[[], Environment],
    seeds: tuple[int, ...] = (0, 1, 17),
    max_steps: int = 128,
) -> ConformanceReport:
    """Exercise a caller-owned zero-argument factory without external services."""
    if not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("provide at least one integer seed")
    if type(max_steps) is not int or max_steps < 2:
        raise ValueError("max_steps must be an integer >= 2")
    checks = []

    def check(name: str, probe: Callable[[], None]) -> None:
        try:
            probe()
        except Exception as exc:
            checks.append(CheckResult(name, False, f"{type(exc).__name__}: {exc}"))
        else:
            checks.append(CheckResult(name, True, "passed bounded probes"))

    def seeded_reset() -> None:
        env = factory()
        for seed in seeds:
            first = env.reset(seed)
            trace = _rollout(env, 1, max_steps)
            _require(env.reset(seed) == first, "reset leaks the previous episode")
            _require(_rollout(env, 1, max_steps) == trace, "same seed/actions changed trace")
            other = factory()
            _require(other.reset(seed) == first, "fresh instance reset differs")
            _require(_rollout(other, 1, max_steps) == trace, "fresh seeded instance differs")

    def isolation() -> None:
        left, right = factory(), factory()
        left.reset(seeds[0])
        right.reset(seeds[-1])
        saved = right.snapshot()
        _rollout(left, 0, max_steps)
        _require(right.snapshot() == saved, "stepping another instance changed state")
        left.reset(seeds[0] + 1000)
        _require(right.snapshot() == saved, "resetting another instance changed state")

    def restoration() -> None:
        for seed in seeds:
            env = factory()
            env.reset(seed)
            start = env.snapshot()
            _require(isinstance(start, Snapshot), "snapshot must be versioned Snapshot")
            for prefix in range(min(env.horizon, env.time_limit or env.horizon)):
                env.restore(start)
                for _ in range(prefix):
                    env.step(1)
                saved = env.snapshot()
                saved_copy = repr(saved)
                trace = _rollout(env, 1, max_steps)
                _require(repr(saved) == saved_copy, "advancing mutated retained snapshot")
                env.restore(saved)
                _require(_rollout(env, 1, max_steps) == trace, "snapshot omitted state/RNG")
                other = factory()
                other.reset(seed + 100)
                other.restore(saved)
                _require(_rollout(other, 1, max_steps) == trace, "cross-instance restore differs")
            env.restore(start)
            _require(env.snapshot() == start, "restoring altered the snapshot payload")

    def masks_and_actions() -> None:
        env = factory()
        _require(env.action_mask() == (False, False), "uninitialized actions must be masked")
        env.reset(seeds[0])
        for invalid in (-1, 2, True, 0.0, "0", None):
            saved = env.snapshot()
            try:
                env.step(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError(f"invalid action accepted: {invalid!r}")
            _require(env.snapshot() == saved, "rejected action mutated state")
        for _ in range(max_steps):
            _require(env.action_mask() == (True, True), "both discrete actions must be legal")
            result = env.step(0)
            if result.terminated or result.truncated:
                _require(env.action_mask() == (False, False), "ended actions must be masked")
                for action in (0, 1):
                    try:
                        env.step(action)
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("step accepted after episode end")
                return
        raise AssertionError("episode exceeded bound")

    def boundaries() -> None:
        env = factory()
        env.reset(seeds[0])
        trace = _rollout(env, 1, max_steps)
        expected_length = min(env.horizon, env.time_limit or env.horizon)
        _require(len(trace) == expected_length, "wrong episode length")
        for index, result in enumerate(trace, 1):
            _require(type(result.terminated) is bool and type(result.truncated) is bool, "end flags must be bool")
            _require(not (result.terminated and result.truncated), "end flags cannot both be true")
            _require(result.observation == Observation(index, env.horizon - index), "observation clock differs")
            if index < expected_length:
                _require(result.reward == 0.0 and not result.terminated and not result.truncated, "early reward/end")
        truncated = env.time_limit is not None and env.time_limit < env.horizon
        last = trace[-1]
        _require(last.truncated == truncated and last.terminated != truncated, "termination/truncation conflated")
        _require(last.reward == 0.0 if truncated else last.reward in (0.0, 1.0), "invalid terminal reward")

    def observations() -> None:
        for seed in seeds:
            left, right = factory(), factory()
            a, b = left.reset(seed), right.reset(seed + 1000)
            _require(type(a) is Observation and a == b == Observation(0, left.horizon), "reset exposes hidden state")
            for _ in range(max_steps):
                a, b = left.step(0), right.step(1)
                _require(type(a.observation) is Observation and type(b.observation) is Observation, "unexpected observation fields")
                _require(a.observation == b.observation, "choice or random seed leaked into observations")
                if a.terminated or a.truncated:
                    break
            else:
                raise AssertionError("episode exceeded bound")

    def distractors() -> None:
        for seed in seeds:
            for first_action in (0, 1):
                env = factory()
                env.reset(seed)
                first = env.step(first_action)
                if first.terminated or first.truncated:
                    continue
                saved = env.snapshot()
                left = _rollout(env, 0, max_steps)
                env.restore(saved)
                right = _rollout(env, 1, max_steps)
                _require(left == right, "distractor action changed the continuation")

    def lifecycle() -> None:
        env = factory()
        for operation in (lambda: env.step(0), env.snapshot):
            try:
                operation()
            except RuntimeError:
                pass
            else:
                raise AssertionError("uninitialized operation accepted")

    def reward_and_oracle() -> None:
        for seed in seeds:
            for action in (0, 1):
                env = factory()
                env.reset(seed)
                truncated = env.time_limit is not None and env.time_limit < env.horizon
                probability = 0.0 if truncated else env.success_probabilities[action]
                _require(env.oracle_value(action) == probability, "oracle differs from declared dynamics")
                trace = _rollout(env, action, max_steps)
                expected = 0.0 if truncated else float(random.Random(seed).random() < probability)
                _require(trace[-1].reward == expected, "reward differs from declared seeded first-action dynamics")

    check("seeded_reset", seeded_reset)
    check("episode_isolation", isolation)
    check("snapshot_replay", restoration)
    check("action_masks_and_rejection", masks_and_actions)
    check("termination_and_truncation", boundaries)
    check("observation_visibility", observations)
    check("distractor_invariance", distractors)
    check("reset_required", lifecycle)
    check("reward_and_oracle", reward_and_oracle)
    return ConformanceReport("delayed-choice/v1", tuple(seeds), tuple(checks))
