"""T2: intentional local reset, restore, mask and reward faults in both tasks."""

from dataclasses import replace
import unittest

from rl_environments.finite_conformance import run_finite_conformance
from rl_environments.finite_tasks import FiniteTaskEnv


class BrokenReset(FiniteTaskEnv):
    def reset(self, seed):
        previous = self._elapsed
        observation = super().reset(seed)
        self._elapsed = previous
        return observation


class BrokenRestore(FiniteTaskEnv):
    def restore(self, snapshot):
        super().restore(snapshot)
        self._state = self._initial_state()
        return self._observation()


class WrongReward(FiniteTaskEnv):
    def step(self, action):
        return replace(super().step(action), reward=0.0)


class WrongMask(FiniteTaskEnv):
    def action_mask(self):
        if self._initialized and not self._ended:
            return (False, True)
        return super().action_mask()


class DetectorTests(unittest.TestCase):
    def test_each_fault_is_detected_for_each_task(self):
        for task in ("chain", "switch"):
            for cls, expected in (
                (BrokenReset, "seeded_reset"),
                (BrokenRestore, "snapshot_replay"),
                (WrongReward, "termination_reward_semantics"),
                (WrongMask, "action_masks_and_rejection"),
            ):
                with self.subTest(task=task, defect=cls.__name__):
                    report = run_finite_conformance(lambda: cls(task))
                    self.assertFalse(report.passed)
                    self.assertIn(expected, {check.name for check in report.checks if not check.passed}, report.to_dict())


if __name__ == "__main__":
    unittest.main()
