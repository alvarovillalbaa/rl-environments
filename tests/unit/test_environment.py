"""T2: synthetic finite tasks only; no services or production data."""

from dataclasses import FrozenInstanceError, replace
import random
import unittest

from rl_environments import DelayedChoiceEnv, Observation, run_conformance


def finish(env, action=1):
    while True:
        result = env.step(action)
        if result.terminated or result.truncated:
            return result


class EnvironmentTests(unittest.TestCase):
    def test_terminal_reward_and_distractors(self):
        env = DelayedChoiceEnv(horizon=3, success_probabilities=(0.0, 1.0))
        self.assertEqual(env.reset(7), Observation(0, 3))
        self.assertEqual(env.step(1).reward, 0.0)
        self.assertEqual(env.step(0).reward, 0.0)
        final = env.step(0)
        self.assertEqual(final.reward, 1.0)
        self.assertTrue(final.terminated)
        self.assertFalse(final.truncated)
        env.reset(7)
        env.step(0)
        self.assertEqual(finish(env).reward, 0.0)

    def test_terminal_probability_uses_declared_seed(self):
        for seed in range(100):
            env = DelayedChoiceEnv(success_probabilities=(0.2, 0.8))
            env.reset(seed)
            self.assertEqual(finish(env).reward, float(random.Random(seed).random() < 0.8))

    def test_truncation_and_equal_boundary(self):
        for limit, terminated, truncated, reward in ((2, False, True, 0), (4, True, False, 1), (5, True, False, 1)):
            env = DelayedChoiceEnv(time_limit=limit, success_probabilities=(1, 1))
            env.reset(4)
            result = finish(env)
            self.assertEqual((result.terminated, result.truncated, result.reward), (terminated, truncated, reward))

    def test_snapshot_replays_randomness_and_can_branch(self):
        env = DelayedChoiceEnv()
        env.reset(1)
        root = env.snapshot()
        env.step(0)
        low = finish(env)
        env.restore(root)
        env.step(1)
        high = finish(env)
        self.assertEqual(low.reward, high.reward)  # Common draw < both thresholds.
        env.reset(0)
        env.step(1)
        saved = env.snapshot()
        expected = finish(env)
        env.restore(saved)
        self.assertEqual(finish(env), expected)

    def test_snapshot_restores_into_independent_instance(self):
        env, other = DelayedChoiceEnv(), DelayedChoiceEnv()
        env.reset(17)
        env.step(0)
        other.restore(env.snapshot())
        self.assertEqual(finish(env), finish(other))

    def test_observations_and_snapshot_are_immutable(self):
        env = DelayedChoiceEnv()
        observation = env.reset(0)
        saved = env.snapshot()
        with self.assertRaises(FrozenInstanceError):
            observation.step = 9
        with self.assertRaises(FrozenInstanceError):
            saved.choice = 1
        self.assertIsInstance(saved.rng_state[1], tuple)
        env.step(1)
        self.assertEqual(saved.step, 0)

    def test_invalid_restores_are_atomic(self):
        env = DelayedChoiceEnv()
        env.reset(2)
        saved = env.snapshot()
        for bad in (
            replace(saved, version="unknown"),
            replace(saved, horizon=5),
            replace(saved, step=1, choice=None),
            replace(saved, step=0, choice=0),
            replace(saved, ended=True),
            replace(saved, step=999),
            replace(saved, rng_state=(1, (), None)),
            {"step": 0},
        ):
            with self.assertRaises(ValueError):
                env.restore(bad)
            self.assertEqual(env.snapshot(), saved)

    def test_all_zero_generator_cannot_replace_a_seeded_episode(self):
        env = DelayedChoiceEnv()
        env.reset(50000)
        env.step(0)
        saved = env.snapshot()
        for first_word in (0, 2**31 - 1):
            for index in (0, 624):
                with self.subTest(first_word=first_word, index=index):
                    invalid = replace(saved, rng_state=(3, (first_word,) + (0,) * 623 + (index,), None))
                    with self.assertRaisesRegex(ValueError, "all-zero"):
                        env.restore(invalid)
                    self.assertEqual(env.snapshot(), saved)
        result = finish(env)
        self.assertEqual((result.reward, result.terminated, result.truncated), (0.0, True, False))

    def test_restore_rejects_noncanonical_config_and_rng_before_replacing_state(self):
        source = DelayedChoiceEnv(time_limit=1, success_probabilities=(0, 1))
        receiver = DelayedChoiceEnv(time_limit=1, success_probabilities=(0, 1))
        source.reset(50000)
        receiver.reset(9)
        receiver.step(0)
        before = receiver.snapshot()
        saved = source.snapshot()
        version, words, gaussian = saved.rng_state
        cases = {
            "float horizon": replace(saved, horizon=float(saved.horizon)),
            "boolean cutoff": replace(saved, time_limit=True),
            "boolean probability": replace(saved, success_probabilities=(False, 1.0)),
            "float RNG version": replace(saved, rng_state=(float(version), words, gaussian)),
            "legacy RNG version": replace(saved, rng_state=(2, words, gaussian)),
            "boolean RNG word": replace(saved, rng_state=(version, (True, *words[1:]), gaussian)),
            "oversized RNG word": replace(saved, rng_state=(version, (2**32, *words[1:]), gaussian)),
            "boolean RNG cursor": replace(saved, rng_state=(version, (*words[:-1], True), gaussian)),
            "integer Gaussian cache": replace(saved, rng_state=(version, words, 0)),
            "list RNG words": replace(saved, rng_state=(version, list(words), gaussian)),
        }
        for name, invalid in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    receiver.restore(invalid)
                self.assertEqual(receiver.snapshot(), before)
                self.assertEqual(receiver.action_mask(), (False, False))

    def test_snapshot_after_end_restores_end(self):
        for limit in (None, 2):
            env = DelayedChoiceEnv(time_limit=limit)
            env.reset(0)
            finish(env)
            saved = env.snapshot()
            env.reset(1)
            env.restore(saved)
            self.assertEqual(env.action_mask(), (False, False))
            with self.assertRaises(RuntimeError):
                env.step(0)

    def test_reset_is_independent_from_global_rng(self):
        env = DelayedChoiceEnv()
        env.reset(0)
        saved = env.snapshot()
        random.seed(1977)
        random.random()
        self.assertEqual(env.snapshot(), saved)

    def test_masks_rejection_and_lifecycle(self):
        env = DelayedChoiceEnv()
        self.assertEqual(env.action_mask(), (False, False))
        with self.assertRaises(RuntimeError):
            env.step(0)
        with self.assertRaises(RuntimeError):
            env.snapshot()
        env.reset(0)
        self.assertEqual(env.action_mask(), (True, True))
        for action in (-1, 2, True, 0.0, "0", None):
            saved = env.snapshot()
            with self.assertRaises(ValueError):
                env.step(action)
            self.assertEqual(env.snapshot(), saved)
        finish(env)
        self.assertEqual(env.action_mask(), (False, False))
        with self.assertRaises(RuntimeError):
            env.step(1)

    def test_oracle_is_exact_and_privileged(self):
        env = DelayedChoiceEnv(success_probabilities=(0.3, 0.7))
        observation = env.reset(9)
        self.assertEqual(env.oracle_value(0), 0.3)
        self.assertEqual(env.oracle_value(1), 0.7)
        self.assertEqual(set(observation.__dataclass_fields__), {"step", "remaining"})
        self.assertEqual(DelayedChoiceEnv(time_limit=1).oracle_value(1), 0.0)

    def test_bad_configuration_rejected(self):
        for kwargs in ({"horizon": 1}, {"horizon": True}, {"horizon": 2.0}, {"time_limit": 0}, {"success_probabilities": (0.2,)}, {"success_probabilities": (0, float("nan"))}, {"success_probabilities": (-1, 1)}):
            with self.assertRaises(ValueError):
                DelayedChoiceEnv(**kwargs)
        with self.assertRaises(ValueError):
            DelayedChoiceEnv().reset(True)

    def test_conformance_accepts_termination_and_truncation(self):
        for limit in (None, 1, 2, 4, 5):
            report = run_conformance(lambda: DelayedChoiceEnv(time_limit=limit))
            self.assertTrue(report.passed, report.to_dict())
            self.assertEqual(len(report.checks), 9)

    def test_conformance_accepts_different_causal_effects(self):
        for probabilities in ((0.0, 1.0), (1.0, 0.0), (0.5, 0.5)):
            report = run_conformance(lambda: DelayedChoiceEnv(success_probabilities=probabilities))
            self.assertTrue(report.passed, report.to_dict())

    def test_conformance_rejects_empty_probes_and_unbounded_tasks(self):
        with self.assertRaises(ValueError):
            run_conformance(DelayedChoiceEnv, seeds=())
        report = run_conformance(lambda: DelayedChoiceEnv(horizon=200), max_steps=10)
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
