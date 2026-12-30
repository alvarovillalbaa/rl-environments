"""T2: deterministic local state machines; no external services or datasets."""

from dataclasses import FrozenInstanceError, replace
import unittest

from rl_environments.finite_conformance import run_finite_conformance
from rl_environments.finite_tasks import FiniteTaskEnv, TaskObservation


class FiniteTaskTests(unittest.TestCase):
    def test_chain_success_and_backtracking(self):
        env = FiniteTaskEnv("chain", time_limit=5)
        self.assertEqual(env.reset(0), TaskObservation("start", 5))
        self.assertEqual(env.step(0).observation, TaskObservation("start", 4))
        self.assertEqual(env.step(1).observation, TaskObservation("middle", 3))
        self.assertEqual(env.step(0).observation, TaskObservation("start", 2))
        self.assertEqual(env.step(1).reward, 0.0)
        final = env.step(1)
        self.assertEqual(final.observation, TaskObservation("goal", 0))
        self.assertEqual((final.reward, final.terminated, final.truncated), (1.0, True, False))

    def test_switch_masks_toggling_and_success(self):
        env = FiniteTaskEnv("switch", time_limit=4)
        self.assertEqual(env.reset(12), TaskObservation("off", 4))
        self.assertEqual(env.action_mask(), (True, False))
        saved = env.snapshot()
        with self.assertRaises(ValueError):
            env.step(1)
        self.assertEqual(env.snapshot(), saved)
        self.assertEqual(env.step(0).observation, TaskObservation("on", 3))
        self.assertEqual(env.action_mask(), (True, True))
        self.assertEqual(env.step(0).observation, TaskObservation("off", 2))
        env.step(0)
        final = env.step(1)
        self.assertEqual((final.reward, final.terminated, final.truncated), (1.0, True, False))

    def test_time_limit_truncates_unfinished_tasks(self):
        for task in ("chain", "switch"):
            env = FiniteTaskEnv(task, time_limit=1)
            env.reset(0)
            result = env.step(0)
            self.assertEqual(result.observation.remaining, 0)
            self.assertEqual((result.reward, result.terminated, result.truncated), (0.0, False, True))
            self.assertEqual(env.action_mask(), (False, False))

    def test_true_terminal_precedes_equal_time_limit(self):
        for task, path in (("chain", (1, 1)), ("switch", (0, 1))):
            env = FiniteTaskEnv(task, time_limit=2)
            env.reset(0)
            for action in path:
                result = env.step(action)
            self.assertEqual((result.reward, result.terminated, result.truncated), (1.0, True, False))

    def test_snapshot_branches_and_independent_restore(self):
        for task, first in (("chain", 1), ("switch", 0)):
            env = FiniteTaskEnv(task)
            env.reset(42)
            env.step(first)
            saved = env.snapshot()
            successful = env.step(1)
            other = FiniteTaskEnv(task)
            self.assertEqual(other.restore(saved), TaskObservation("middle" if task == "chain" else "on", 3))
            self.assertEqual(other.step(1), successful)
            env.restore(saved)
            alternative = env.step(0)
            self.assertEqual(alternative.reward, 0.0)
            self.assertNotEqual(alternative.observation.state, "goal")
            self.assertEqual(saved.elapsed, 1)

    def test_snapshot_and_observation_are_immutable(self):
        env = FiniteTaskEnv()
        observation = env.reset(0)
        saved = env.snapshot()
        with self.assertRaises(FrozenInstanceError):
            observation.state = "goal"
        with self.assertRaises(FrozenInstanceError):
            saved.state = "goal"

    def test_invalid_snapshots_are_rejected_atomically(self):
        for task in ("chain", "switch"):
            env = FiniteTaskEnv(task)
            env.reset(0)
            saved = env.snapshot()
            bad_snapshots = (
                replace(saved, version="unknown"),
                replace(saved, task="switch" if task == "chain" else "chain"),
                replace(saved, time_limit=5),
                replace(saved, time_limit=True),
                replace(saved, state="unreachable"),
                replace(saved, state="goal", elapsed=1, ended=True),
                replace(saved, elapsed=True),
                replace(saved, elapsed=5),
                replace(saved, ended=True),
                replace(saved, ended=0),
                {"state": "start"},
            )
            for bad in bad_snapshots:
                with self.subTest(task=task, bad=bad):
                    with self.assertRaises(ValueError):
                        env.restore(bad)
                    self.assertEqual(env.snapshot(), saved)
            if task == "switch":
                for state, elapsed in (("on", 2), ("off", 1), ("goal", 3)):
                    with self.assertRaises(ValueError):
                        env.restore(replace(saved, state=state, elapsed=elapsed, ended=state == "goal"))

    def test_ended_snapshot_restores_ended_lifecycle(self):
        for task in ("chain", "switch"):
            env = FiniteTaskEnv(task, time_limit=1)
            env.reset(0)
            env.step(0)
            saved = env.snapshot()
            env.reset(0)
            env.restore(saved)
            self.assertEqual(env.action_mask(), (False, False))
            with self.assertRaises(RuntimeError):
                env.step(0)

    def test_seed_independence_and_reset(self):
        for task in ("chain", "switch"):
            env = FiniteTaskEnv(task)
            first = env.reset(0)
            saved = env.snapshot()
            env.step(0)
            self.assertEqual(env.reset(999), first)
            self.assertEqual(env.snapshot(), saved)

    def test_invalid_actions_preserve_state_and_reset_required(self):
        for task in ("chain", "switch"):
            env = FiniteTaskEnv(task)
            self.assertEqual(env.action_mask(), (False, False))
            with self.assertRaises(RuntimeError):
                env.step(0)
            with self.assertRaises(RuntimeError):
                env.snapshot()
            env.reset(0)
            for action in (-1, 2, True, 0.0, "0", None):
                saved = env.snapshot()
                with self.assertRaises(ValueError):
                    env.step(action)
                self.assertEqual(env.snapshot(), saved)

    def test_bad_configuration_rejected(self):
        for kwargs in ({"task": "other"}, {"time_limit": 0}, {"time_limit": True}, {"time_limit": 2.0}):
            with self.assertRaises(ValueError):
                FiniteTaskEnv(**kwargs)
        with self.assertRaises(ValueError):
            FiniteTaskEnv().reset(True)

    def test_conformance_covers_both_tasks_and_boundaries(self):
        for task in ("chain", "switch"):
            for limit in (1, 2, 3, 4, 8):
                report = run_finite_conformance(lambda: FiniteTaskEnv(task, limit))
                self.assertTrue(report.passed, report.to_dict())
                self.assertEqual(report.contract, f"{task}/v1")
                self.assertEqual(len(report.checks), 6)

    def test_conformance_probe_bounds(self):
        with self.assertRaises(ValueError):
            run_finite_conformance(FiniteTaskEnv, seeds=())
        self.assertFalse(run_finite_conformance(lambda: FiniteTaskEnv(time_limit=200), max_steps=4).passed)


if __name__ == "__main__":
    unittest.main()
