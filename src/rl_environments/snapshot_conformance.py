"""Audit cold and previously used snapshot targets on complete bounded prefixes."""

import argparse
from dataclasses import dataclass, fields, is_dataclass, replace
import json
import random

from .conformance import CheckResult, ConformanceReport
from .environment import DelayedChoiceEnv, Observation, Snapshot, StepResult
from .finite_conformance import _mask, _next
from .finite_tasks import FiniteTaskEnv, TaskObservation, TaskSnapshot, TaskStepResult


@dataclass(frozen=True)
class SnapshotConformanceReport(ConformanceReport):
    """The prefix count includes both live and ended snapshots for every seed."""

    prefix_cases: int


@dataclass(frozen=True)
class _Expected:
    observation: Observation | TaskObservation
    snapshot: Snapshot | TaskSnapshot
    mask: tuple[bool, bool]
    step: StepResult | TaskStepResult


def _reference(task, configuration, seed, prefix):
    elapsed = len(prefix)
    if task == "delayed-choice":
        horizon, probabilities, limit = configuration
        choice = prefix[0] if prefix else None
        terminated = elapsed == horizon
        truncated = limit is not None and elapsed == limit and not terminated
        ended = terminated or truncated
        rng = random.Random(seed)
        reward = float(rng.random() < probabilities[choice]) if terminated else 0.0
        observation = Observation(elapsed, horizon - elapsed)
        saved = Snapshot("delayed-choice/v1", horizon, probabilities, limit, elapsed, choice, ended, rng.getstate())
        return _Expected(observation, saved, (not ended, not ended), StepResult(observation, reward, terminated, truncated))

    limit, = configuration
    state = "start" if task == "chain" else "off"
    for action in prefix:
        state = _next(task, state, action)
    terminated = state == "goal"
    truncated = elapsed == limit and not terminated
    observation = TaskObservation(state, limit - elapsed)
    saved = TaskSnapshot(f"{task}/v1", task, limit, state, elapsed, terminated or truncated)
    return _Expected(observation, saved, _mask(task, state, elapsed, limit),
                     TaskStepResult(observation, float(terminated), terminated, truncated))


def _prefixes(task, config, seed, bound):
    pending = [()]
    result = []
    while pending:
        if len(result) == bound:
            raise ValueError("complete coverage exceeds the prefix bound")
        prefix = pending.pop()
        result.append(prefix)
        mask = _reference(task, config, seed, prefix).mask
        pending.extend((*prefix, a) for a in (1, 0) if mask[a])
    return result


def _same(actual, expected, detail, path=""):
    if type(actual) is not type(expected):
        raise AssertionError(f"{detail}: {path or 'result'} expected {type(expected).__name__}, "
                             f"got {type(actual).__name__}")
    if is_dataclass(expected):
        for field in fields(expected):
            child = f"{path}.{field.name}" if path else field.name
            _same(getattr(actual, field.name), getattr(expected, field.name), detail, child)
    elif type(expected) is tuple:
        if len(actual) != len(expected):
            raise AssertionError(f"{detail}: {path or 'result'} tuple length differs")
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            _same(actual_item, expected_item, detail, f"{path or 'result'}[{index}]")
    elif actual != expected:
        raise AssertionError(detail)


def _raises(error, operation, detail):
    try:
        operation()
    except error:
        pass
    else:
        raise AssertionError(detail)


def _used_target(factory, seed):
    env = factory()
    env.reset(seed + 101)
    env.step(0)
    return env


def run_snapshot_conformance(factory, *, task, seeds=(0, 1, 17), max_prefix_cases=1024):
    """Verify every legal native prefix within a caller-supplied case bound.

    A cold target receives restore before any reset. A used target has stepped
    a different episode. Each target tries both action values after restore, so
    live masks, termination and truncation are exercised under both lifecycles.
    """
    if task not in ("delayed-choice", "chain", "switch"):
        raise ValueError("provide a supported native task")
    if not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("provide at least one integer seed")
    if type(max_prefix_cases) is not int or max_prefix_cases < 1:
        raise ValueError("max_prefix_cases must be an integer >= 1")
    template = factory()
    if task == "delayed-choice":
        configuration = (template.horizon, template.success_probabilities, template.time_limit)
    else:
        if template.task != task:
            raise ValueError("factory does not match the declared task")
        configuration = (template.time_limit,)
    prefixes = _prefixes(task, configuration, seeds[0], max_prefix_cases // len(seeds))

    def restore_and_step(seed, prefix, expected, mode):
        source = factory()
        source.reset(seed)
        for action in prefix:
            source.step(action)
        saved = source.snapshot()
        _same(saved, expected.snapshot, "native source snapshot differs from the reference")
        for action, legal in enumerate(expected.mask):
            target = factory() if mode == "cold_restore" else _used_target(factory, seed)
            _same(target.restore(saved), expected.observation, "restore returned the wrong observation")
            _same(target.snapshot(), expected.snapshot, "restored snapshot differs from the source")
            _same(target.action_mask(), expected.mask, "restored action mask differs from the reference")
            if legal:
                following = _reference(task, configuration, seed, (*prefix, action))
                _same(target.step(action), following.step, "transition from restored snapshot differs from the reference")
                _same(target.snapshot(), following.snapshot, "post-step snapshot differs from the reference")
            else:
                error = RuntimeError if expected.snapshot.ended else ValueError
                _raises(error, lambda: target.step(action), "restored target accepted an unavailable action")
                _same(target.snapshot(), expected.snapshot, "rejected action changed the restored state")
            _same(source.snapshot(), expected.snapshot, "stepping a restored target mutated its source")

    def reject_restore(seed, expected):
        target = _used_target(factory, seed)
        before = target.snapshot()
        saved = expected.snapshot
        invalid = [replace(saved, version="unknown/v1"), replace(saved, time_limit=(saved.time_limit or 1) + 1)]
        if task == "delayed-choice":
            invalid.append(replace(saved, rng_state=()))
        else:
            invalid.append(replace(saved, elapsed=-1))
        for payload in invalid:
            _raises(ValueError, lambda: target.restore(payload), "restored target accepted an invalid snapshot")
            _same(target.snapshot(), before, "rejected restore changed the existing episode")

    checks = []
    for mode in ("cold_restore", "used_target_restore", "atomic_rejection"):
        try:
            for seed in seeds:
                for prefix in prefixes:
                    expected = _reference(task, configuration, seed, prefix)
                    if mode == "atomic_rejection":
                        reject_restore(seed, expected)
                    else:
                        restore_and_step(seed, prefix, expected, mode)
        except Exception as exc:
            checks.append(CheckResult(mode, False, f"seed={seed}, prefix={prefix}: {type(exc).__name__}: {exc}"))
        else:
            checks.append(CheckResult(mode, True, "passed all bounded prefix cases"))
    return SnapshotConformanceReport(f"{task}/snapshot-conformance/v2", tuple(seeds), tuple(checks), len(prefixes) * len(seeds))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("delayed-choice", "chain", "switch"), required=True)
    parser.add_argument("--time-limit", type=int)
    parser.add_argument("--max-prefix-cases", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.task == "delayed-choice":
        factory = lambda: DelayedChoiceEnv(time_limit=args.time_limit)
    else:
        limit = 4 if args.time_limit is None else args.time_limit
        factory = lambda: FiniteTaskEnv(args.task, limit)
    try:
        report = run_snapshot_conformance(factory, task=args.task, max_prefix_cases=args.max_prefix_cases)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
