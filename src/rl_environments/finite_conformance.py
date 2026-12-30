"""Task-specific conformance probes for deterministic chain/v1 and switch/v1."""

import argparse
from collections import deque
import json
from typing import Callable

from .conformance import CheckResult, ConformanceReport
from .finite_tasks import FiniteTaskEnv, TaskObservation, TaskSnapshot, TaskStepResult


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(detail)


def _mask(task: str, state: str, elapsed: int, limit: int) -> tuple[bool, bool]:
    if state == "goal" or elapsed == limit:
        return (False, False)
    return (True, task == "chain" or state == "on")


def _next(task: str, state: str, action: int) -> str:
    # Independent transition table is the conformance reference, not env code.
    transitions = {
        "chain": {("start", 0): "start", ("start", 1): "middle", ("middle", 0): "start", ("middle", 1): "goal"},
        "switch": {("off", 0): "on", ("on", 0): "off", ("on", 1): "goal"},
    }
    return transitions[task][(state, action)]


def _reachable(task: str, limit: int, max_steps: int):
    """One path per reachable state/clock; linear state count, bounded depth."""
    _require(limit <= max_steps, "time limit exceeds conformance step bound")
    initial = "start" if task == "chain" else "off"
    pending = deque([(initial, 0, ())])
    seen = {(initial, 0)}
    while pending:
        state, elapsed, path = pending.popleft()
        yield state, elapsed, path
        for action, legal in enumerate(_mask(task, state, elapsed, limit)):
            if not legal:
                continue
            next_state = _next(task, state, action)
            key = (next_state, elapsed + 1)
            if key not in seen:
                seen.add(key)
                pending.append((next_state, elapsed + 1, path + (action,)))


def _replay(env: FiniteTaskEnv, path: tuple[int, ...], seed: int = 0) -> TaskObservation:
    observation = env.reset(seed)
    for action in path:
        observation = env.step(action).observation
    return observation


def run_finite_conformance(
    factory: Callable[[], FiniteTaskEnv],
    seeds: tuple[int, ...] = (0, 1, 17),
    max_steps: int = 128,
) -> ConformanceReport:
    """Exercise all reachable states/clocks under a bounded native contract.

    The reference cases do not enumerate every historical action sequence that
    reaches a state. A defective implementation with hidden path-dependent state
    can therefore still escape these probes; this is not universal certification.
    """
    if not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("provide at least one integer seed")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be an integer >= 1")
    template = factory()
    task, limit = template.task, template.time_limit
    if task not in ("chain", "switch"):
        raise ValueError("finite conformance requires chain or switch")
    checks = []

    def check(name, probe):
        try:
            probe()
        except Exception as exc:
            checks.append(CheckResult(name, False, f"{type(exc).__name__}: {exc}"))
        else:
            checks.append(CheckResult(name, True, "passed bounded reachable-state probes"))

    def seeded_reset():
        env = factory()
        initial = TaskObservation("start" if task == "chain" else "off", limit)
        for seed in seeds:
            _require(env.reset(seed) == initial, "reset clock/state differs")
            saved = env.snapshot()
            for _ in range(min(limit, max_steps)):
                result = env.step(next(action for action, legal in enumerate(env.action_mask()) if legal))
                if result.terminated or result.truncated:
                    break
            _require(env.reset(seed) == initial and env.snapshot() == saved, "reset leaks an earlier episode")
            other = factory()
            _require(other.reset(seed + 1) == initial and other.snapshot() == saved, "deterministic task varies by seed/instance")

    def isolation():
        left, right = factory(), factory()
        left.reset(seeds[0])
        right.reset(seeds[-1])
        saved = right.snapshot()
        left.step(0)
        _require(right.snapshot() == saved, "stepping another instance changed state")
        left.reset(seeds[0] + 1)
        _require(right.snapshot() == saved, "resetting another instance changed state")

    def snapshot_replay():
        for state, elapsed, path in _reachable(task, limit, max_steps):
            env = factory()
            expected = TaskObservation(state, limit - elapsed)
            _require(_replay(env, path) == expected, "replayed observation differs")
            saved = env.snapshot()
            _require(type(saved) is TaskSnapshot, "expected immutable native TaskSnapshot")
            saved_repr = repr(saved)
            for action, legal in enumerate(_mask(task, state, elapsed, limit)):
                if not legal:
                    continue
                env.restore(saved)
                result = env.step(action)
                _require(repr(saved) == saved_repr, "advance mutated retained snapshot")
                _require(env.restore(saved) == expected and env.step(action) == result, "snapshot omitted transition state")
                other = factory()
                _require(other.restore(saved) == expected and other.step(action) == result, "cross-instance restore differs")
            _require(env.restore(saved) == expected and env.snapshot() == saved, "snapshot did not restore exactly")

    def masks_and_rejection():
        env = factory()
        _require(env.action_mask() == (False, False), "uninitialized actions must be masked")
        for operation in (lambda: env.step(0), env.snapshot):
            try:
                operation()
            except RuntimeError:
                pass
            else:
                raise AssertionError("reset required before operation")
        for state, elapsed, path in _reachable(task, limit, max_steps):
            _replay(env, path)
            expected = _mask(task, state, elapsed, limit)
            actual = env.action_mask()
            _require(type(actual) is tuple and all(type(x) is bool for x in actual) and actual == expected, "action mask disagrees with state")
            ended = not any(expected)
            for action in (-1, 2, True, 0.0, "0", None, 0, 1):
                if type(action) is int and action in (0, 1) and expected[action]:
                    continue
                saved = env.snapshot()
                valid_type = type(action) is int and action in (0, 1)
                expected_error = RuntimeError if ended and valid_type else ValueError
                try:
                    env.step(action)
                except expected_error:
                    pass
                else:
                    raise AssertionError(f"invalid/masked/ended action accepted: {action!r}")
                _require(env.snapshot() == saved, "rejected action changed state")

    def observation_visibility():
        for state, elapsed, path in _reachable(task, limit, max_steps):
            for seed in seeds:
                env = factory()
                observation = _replay(env, path, seed)
                _require(type(observation) is TaskObservation, "unexpected observation payload")
                _require(observation == TaskObservation(state, limit - elapsed), "observation exposes undeclared state/clock")

    def termination_reward_semantics():
        for state, elapsed, path in _reachable(task, limit, max_steps):
            for action, legal in enumerate(_mask(task, state, elapsed, limit)):
                if not legal:
                    continue
                env = factory()
                _replay(env, path)
                result = env.step(action)
                next_state = _next(task, state, action)
                terminated = next_state == "goal"
                truncated = not terminated and elapsed + 1 == limit
                expected = TaskStepResult(TaskObservation(next_state, limit - elapsed - 1), float(terminated), terminated, truncated)
                _require(type(result) is TaskStepResult and result == expected, "transition/reward/end flags disagree with reference")
                _require(type(result.terminated) is bool and type(result.truncated) is bool, "end flags must be bool")

    check("seeded_reset", seeded_reset)
    check("episode_isolation", isolation)
    check("snapshot_replay", snapshot_replay)
    check("action_masks_and_rejection", masks_and_rejection)
    check("observation_visibility", observation_visibility)
    check("termination_reward_semantics", termination_reward_semantics)
    return ConformanceReport(f"{task}/v1", tuple(seeds), tuple(checks))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("chain", "switch"), required=True)
    parser.add_argument("--time-limit", type=int, default=4)
    args = parser.parse_args(argv)
    report = run_finite_conformance(lambda: FiniteTaskEnv(args.task, args.time_limit))
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
