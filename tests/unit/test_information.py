from dataclasses import fields, replace
from fractions import Fraction
import unittest

from rl_environments.information import (InformationConfig, InformationEnv, InformationObservation,
    config_from_dict, config_to_dict, outcome_distribution, snapshot_from_dict, snapshot_to_dict, validate_snapshot)


class InformationTests(unittest.TestCase):
    def test_strict_config(self):
        for kw in ({'prior_zero': .5}, {'sensor_accuracy': True}, {'noise_values': True}, {'horizon': 0},
                   {'sensor_accuracy': Fraction(1, 257)}, {'noise_values': 257}):
            with self.assertRaises(ValueError):
                InformationConfig(**kw)

    def test_lifecycle(self):
        env = InformationEnv()
        self.assertEqual(env.action_mask(), (False,)*4)
        with self.assertRaises(RuntimeError):
            env.step(0)
        env.reset(seed=4)
        self.assertEqual(env.action_mask(), (True,)*4)
        env.step(2)
        self.assertEqual(env.action_mask(), (False,)*4)
        with self.assertRaises(RuntimeError):
            env.step(1)

    def test_observation_hides_target_and_seed(self):
        self.assertEqual([f.name for f in fields(InformationObservation)], ['kind', 'value', 'remaining', 'step'])
        self.assertEqual(InformationEnv().reset(seed=1), InformationEnv().reset(seed=2))

    def test_repeat_and_isolation(self):
        a, b = InformationEnv(), InformationEnv()
        a.reset(seed=7)
        b.reset(seed=7)
        root = b.snapshot()
        first = a.step(1)
        self.assertEqual(root, b.snapshot())
        self.assertEqual(first, b.step(1))

    def test_exact_probe_distribution(self):
        for target in (0, 1):
            outcomes = outcome_distribution(InformationConfig(sensor_accuracy=Fraction(3, 4)), target, 8, 0)
            self.assertEqual({o.result.observation.value: o.probability for o in outcomes}, {target: Fraction(3, 4), 1-target: Fraction(1, 4)})

    def test_screen_kernel_is_independent_of_target(self):
        cfg = InformationConfig(noise_values=16)
        zero = outcome_distribution(cfg, 0, 8, 1)
        one = outcome_distribution(cfg, 1, 8, 1)
        self.assertEqual(zero, one)
        self.assertEqual(len(zero), 16)
        self.assertTrue(all(o.probability == Fraction(1, 16) for o in zero))

    def test_screen_does_not_move_probe_tape_and_detects_coupled_fault(self):
        class Coupled(InformationEnv):
            def _sample(self, channel, index, bound):
                return super()._sample(channel, len(self.snapshot().actions) if channel == 'probe' else index, bound)
        faulty_differences = 0
        for seed in range(32):
            direct, distracted, faulty = InformationEnv(), InformationEnv(), Coupled()
            for env in (direct, distracted, faulty):
                env.reset(seed=seed)
            distracted.step(1)
            faulty.step(1)
            a = direct.step(0).observation.value
            self.assertEqual(a, distracted.step(0).observation.value)
            faulty_differences += a != faulty.step(0).observation.value
        self.assertGreater(faulty_differences, 0)

    def test_commit_wins_at_horizon(self):
        env = InformationEnv(InformationConfig(horizon=1))
        env.reset(seed=4)
        step = env.step(2+env.snapshot().target)
        self.assertEqual((step.reward, step.terminated, step.truncated), (1, True, False))

    def test_probe_and_tv_truncate_without_reward(self):
        for action in (0, 1):
            env = InformationEnv(InformationConfig(horizon=1))
            env.reset(seed=4)
            result = env.step(action)
            self.assertEqual((result.reward, result.terminated, result.truncated), (0, False, True))

    def test_invalid_action_is_atomic(self):
        env = InformationEnv()
        env.reset(seed=3)
        root = env.snapshot()
        for action in (True, -1, 4, 1.0, None):
            with self.assertRaises(ValueError):
                env.step(action)
            self.assertEqual(env.snapshot(), root)

    def test_cross_instance_restore_replays_future(self):
        a, b = InformationEnv(), InformationEnv()
        a.reset(seed=9)
        a.step(1)
        saved = a.snapshot()
        b.restore(saved)
        self.assertEqual(a.step(0), b.step(0))
        self.assertEqual(a.step(1), b.step(1))

    def test_forged_restore_is_atomic(self):
        env = InformationEnv()
        env.reset(seed=9)
        root = env.snapshot()
        for broken in (replace(root, target=1-root.target), replace(root, total_reward=True), replace(root, value=True),
                       replace(root, terminated=True), replace(root, actions=(True,)), replace(root, version='old')):
            with self.assertRaises(ValueError):
                env.restore(broken)
            self.assertEqual(env.snapshot(), root)

    def test_strict_json_probabilities_and_fields(self):
        good = config_to_dict(InformationConfig())
        self.assertEqual(config_to_dict(config_from_dict(good)), good)
        for bad in ({**good, 'extra': 1}, {**good, 'prior_zero': [2, 4]}, {**good, 'prior_zero': [True, 2]}):
            with self.assertRaises(ValueError):
                config_from_dict(bad)

    def test_complete_episode_json_and_partial_rejection(self):
        env = InformationEnv()
        env.reset(seed=12)
        with self.assertRaises(ValueError):
            validate_snapshot(env.snapshot(), complete=True)
        env.step(0)
        env.step(3)
        record = env.snapshot()
        self.assertEqual(snapshot_from_dict(snapshot_to_dict(record), complete=True), record)
        with self.assertRaises(ValueError):
            snapshot_from_dict({**snapshot_to_dict(record), 'target': 1-record.target}, complete=True)


if __name__ == '__main__':
    unittest.main()
