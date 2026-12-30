"""T2 faults at the boundary between an episode snapshot and a new instance."""

from dataclasses import replace
import unittest

from rl_environments import DelayedChoiceEnv, run_conformance
from rl_environments.finite_conformance import run_finite_conformance
from rl_environments.finite_tasks import FiniteTaskEnv
from rl_environments.snapshot_conformance import run_snapshot_conformance


class ColdRestoreLosesFirstChoice(DelayedChoiceEnv):
    def restore(self, snapshot):
        cold = not self._initialized
        observation = super().restore(snapshot)
        if cold and snapshot.choice == 0:
            self._choice = 1
        return observation


class ColdRestoreReopensEpisode(FiniteTaskEnv):
    def restore(self, snapshot):
        cold = not self._initialized
        observation = super().restore(snapshot)
        if cold and snapshot.ended:
            self._ended = False
        return observation


class RejectedRestoreLeaksState(FiniteTaskEnv):
    def restore(self, snapshot):
        try:
            return super().restore(snapshot)
        except ValueError:
            self._elapsed = 0
            raise


class FloatClock(DelayedChoiceEnv):
    def restore(self, snapshot):
        cold = not self._initialized
        observed = super().restore(snapshot)
        return replace(observed, step=float(observed.step)) if cold else observed


class BooleanRewards(FiniteTaskEnv):
    def step(self, action):
        result = super().step(action)
        return replace(result, reward=bool(result.reward))


class BooleanProbabilities(DelayedChoiceEnv):
    def __init__(self):
        super().__init__(success_probabilities=(0.0, 1.0))

    def snapshot(self):
        return replace(super().snapshot(), success_probabilities=(False, True))


class RejectedRestoreChangesClockType(FiniteTaskEnv):
    def restore(self, snapshot):
        try:
            return super().restore(snapshot)
        except ValueError:
            self._elapsed = bool(self._elapsed)
            raise


class SnapshotConformanceTests(unittest.TestCase):
    def test_healthy_configs_cover_both_ends_and_all_prefixes(self):
        for task, factory, expected in (
            ("delayed-choice", DelayedChoiceEnv, 31),
            ("delayed-choice", lambda: DelayedChoiceEnv(time_limit=2), 7),
            ("chain", lambda: FiniteTaskEnv("chain", 2), 7),
            ("switch", lambda: FiniteTaskEnv("switch", 2), 4),
        ):
            with self.subTest(task=task, factory=factory):
                report = run_snapshot_conformance(factory, task=task, seeds=(17,))
                self.assertTrue(report.passed, report.to_dict())
                self.assertEqual(report.contract, f"{task}/snapshot-conformance/v2")
                self.assertEqual(report.prefix_cases, expected)

    def test_prefix_bound_rejects_incomplete_coverage(self):
        with self.assertRaisesRegex(ValueError, "prefix bound"):
            run_snapshot_conformance(DelayedChoiceEnv, task="delayed-choice", seeds=(0, 17), max_prefix_cases=61)
        report = run_snapshot_conformance(DelayedChoiceEnv, task="delayed-choice", seeds=(0, 17), max_prefix_cases=62)
        self.assertTrue(report.passed)
        self.assertEqual(report.prefix_cases, 62)

    def test_lost_choice_escapes_previous_warm_restore(self):
        self.assertTrue(run_conformance(ColdRestoreLosesFirstChoice).passed)
        report = run_snapshot_conformance(ColdRestoreLosesFirstChoice, task="delayed-choice")
        failures = {c.name: c.detail for c in report.checks if not c.passed}
        self.assertEqual(set(failures), {"cold_restore"})
        self.assertIn("prefix=(0,)", failures["cold_restore"])

    def test_terminal_and_truncated_states_cannot_reopen_when_cloned(self):
        for task in ("chain", "switch"):
            with self.subTest(task=task):
                factory = lambda: ColdRestoreReopensEpisode(task)
                self.assertTrue(run_finite_conformance(factory).passed)
                report = run_snapshot_conformance(factory, task=task)
                self.assertEqual([c.name for c in report.checks if not c.passed], ["cold_restore"])

    def test_rejected_restore_must_preserve_an_existing_episode(self):
        factory = lambda: RejectedRestoreLeaksState("chain")
        self.assertTrue(run_finite_conformance(factory).passed)
        report = run_snapshot_conformance(factory, task="chain")
        self.assertEqual([c.name for c in report.checks if not c.passed], ["atomic_rejection"])

    def test_equal_values_with_wrong_field_types_fail_the_affected_checks(self):
        both = ("cold_restore", "used_target_restore")
        for task, factory, failed, detail in (
            ("delayed-choice", FloatClock, ("cold_restore",), "step expected int, got float"),
            ("chain", BooleanRewards, both, "reward expected float, got bool"),
            ("delayed-choice", BooleanProbabilities, both, "success_probabilities[0] expected float, got bool"),
            ("chain", RejectedRestoreChangesClockType, ("atomic_rejection",), "elapsed expected int, got bool"),
        ):
            with self.subTest(factory=factory):
                report = run_snapshot_conformance(factory, task=task, seeds=(17,))
                failures = {c.name: c.detail for c in report.checks if not c.passed}
                self.assertEqual(tuple(failures), failed)
                for reason in failures.values():
                    self.assertIn(detail, reason)
