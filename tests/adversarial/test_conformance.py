"""T2: intentionally broken local environments test the checker itself."""

from dataclasses import replace
import random
import unittest

from rl_environments import DelayedChoiceEnv, StepResult, run_conformance


class BrokenReset(DelayedChoiceEnv):
    def reset(self, seed):
        old_step = self._step
        observation = super().reset(seed)
        self._step = old_step
        return observation


class SharedRandomness(DelayedChoiceEnv):
    shared = random.Random(0)

    def __init__(self):
        super().__init__()
        self._rng = self.shared


class MissingRandomRestore(DelayedChoiceEnv):
    def restore(self, snapshot):
        result = super().restore(snapshot)
        self._rng.seed(0)
        return result


class WrongMask(DelayedChoiceEnv):
    def action_mask(self):
        if self._initialized and not self._ended:
            return (True, False)
        return super().action_mask()


class PermissiveActions(DelayedChoiceEnv):
    def step(self, action):
        return super().step(int(bool(action)))


class AcceptsAfterEnd(DelayedChoiceEnv):
    def step(self, action):
        if self._ended:
            return StepResult(self._observation(), 0.0, True, False)
        return super().step(action)


class ConflatedTruncation(DelayedChoiceEnv):
    def __init__(self):
        super().__init__(time_limit=2)

    def step(self, action):
        result = super().step(action)
        return replace(result, terminated=result.terminated or result.truncated, truncated=False)


class LeaksChoice(DelayedChoiceEnv):
    def _observation(self):
        return {"step": self._step, "remaining": self.horizon - self._step, "choice": self._choice}


class RewardFromDistractor(DelayedChoiceEnv):
    def step(self, action):
        result = super().step(action)
        if result.terminated:
            return replace(result, reward=float(action))
        return result


class MutableSnapshot(DelayedChoiceEnv):
    def snapshot(self):
        return {"state": self.__dict__}


class AlwaysZeroReward(DelayedChoiceEnv):
    def step(self, action):
        return replace(super().step(action), reward=0.0)


class WrongOracle(DelayedChoiceEnv):
    def oracle_value(self, action):
        return 0.5


class DetectorTests(unittest.TestCase):
    def test_known_defects_are_detected(self):
        cases = (
            (BrokenReset, "seeded_reset"),
            (SharedRandomness, "episode_isolation"),
            (MissingRandomRestore, "snapshot_replay"),
            (WrongMask, "action_masks_and_rejection"),
            (PermissiveActions, "action_masks_and_rejection"),
            (AcceptsAfterEnd, "action_masks_and_rejection"),
            (ConflatedTruncation, "termination_and_truncation"),
            (LeaksChoice, "observation_visibility"),
            (RewardFromDistractor, "distractor_invariance"),
            (MutableSnapshot, "snapshot_replay"),
            (AlwaysZeroReward, "reward_and_oracle"),
            (WrongOracle, "reward_and_oracle"),
        )
        for factory, expected in cases:
            with self.subTest(defect=factory.__name__):
                report = run_conformance(factory)
                self.assertFalse(report.passed)
                self.assertIn(expected, {check.name for check in report.checks if not check.passed}, report.to_dict())


if __name__ == "__main__":
    unittest.main()
