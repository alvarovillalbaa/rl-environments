from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
import unittest

from rl_environments.cooperation import (CooperationConfig, CooperationEnv,
    config_from_dict, config_to_dict, snapshot_from_dict, snapshot_to_dict)


class CooperationTests(unittest.TestCase):
    """T1 hand expectations and T2 bounded native episodes; no external target."""
    def test_perfect_four_symbol_code(self):
        for seed in range(32):
            env = CooperationEnv()
            speaker = env.reset(seed=seed)
            sent = env.step('speaker', speaker.value)
            result = env.step('listener', sent.observation.value)
            self.assertEqual(result.reward, 1)
            self.assertTrue(result.terminated)
            self.assertFalse(result.truncated)

    def test_channel_changes_delivery_only(self):
        env = CooperationEnv(CooperationConfig(channel=(3, 2, 1, 0)))
        target = env.reset(seed=1).value
        heard = env.step('speaker', target).observation
        self.assertEqual(heard.value, 3-target)
        self.assertEqual(env.step('listener', 3-heard.value).reward, 1)

    def test_private_role_observations(self):
        listener = []
        targets = set()
        for seed in range(32):
            env = CooperationEnv()
            first = env.reset(seed=seed)
            targets.add(first.value)
            listener.append(env.step('speaker', 0).observation)
        self.assertEqual(targets, {0, 1, 2, 3})
        self.assertEqual(len(set(listener)), 1)
        self.assertEqual(asdict(listener[0]), {'role': 'listener', 'value': 0, 'remaining': 1, 'step': 1})

    def test_wrong_role_and_invalid_actions_are_atomic(self):
        env = CooperationEnv()
        env.reset(seed=0)
        before = env.snapshot()
        for role, action in [('listener', 0), ('unknown', 0), ('speaker', True), ('speaker', -1), ('speaker', 4)]:
            with self.assertRaises(ValueError):
                env.step(role, action)
            self.assertEqual(env.snapshot(), before)

    def test_action_masks_follow_actor(self):
        env = CooperationEnv(CooperationConfig(symbols=2))
        self.assertEqual(env.action_mask('speaker'), (False, False))
        env.reset(seed=0)
        self.assertEqual(env.action_mask('listener'), (False,)*4)
        self.assertEqual(env.action_mask('speaker'), (True, True))
        env.step('speaker', 0)
        self.assertEqual(env.action_mask('speaker'), (False, False))
        self.assertEqual(env.action_mask('listener'), (True,)*4)
        env.step('listener', 0)
        self.assertEqual(env.action_mask('listener'), (False,)*4)

    def test_truncation_after_send(self):
        env = CooperationEnv(CooperationConfig(time_limit=1))
        env.reset(seed=0)
        result = env.step('speaker', 0)
        self.assertEqual(result.reward, 0)
        self.assertTrue(result.truncated)
        self.assertFalse(result.terminated)
        self.assertEqual(result.observation.role, 'terminal')
        self.assertIsNone(result.observation.value)
        with self.assertRaises(RuntimeError):
            env.step('listener', 0)

    def test_wrong_final_guess_still_terminates(self):
        env = CooperationEnv()
        target = env.reset(seed=0).value
        env.step('speaker', 0)
        result = env.step('listener', (target+1) % 4)
        self.assertEqual(result.reward, 0)
        self.assertTrue(result.terminated)
        self.assertFalse(result.truncated)

    def test_boundaries_require_reset(self):
        env = CooperationEnv()
        with self.assertRaises(RuntimeError):
            env.step('speaker', 0)
        env.reset(seed=0)
        env.step('speaker', 0)
        env.step('listener', 0)
        with self.assertRaises(RuntimeError):
            env.step('listener', 0)

    def test_reset_and_instance_isolation(self):
        a, b = CooperationEnv(), CooperationEnv()
        first = a.reset(seed=7)
        b.reset(seed=8)
        b.step('speaker', 1)
        self.assertEqual(a.reset(seed=7), first)
        self.assertEqual(a.snapshot().actions, ())

    def test_cross_instance_prefix_restore(self):
        a, b = CooperationEnv(), CooperationEnv()
        a.reset(seed=7)
        a.step('speaker', 3)
        b.reset(seed=1)
        self.assertEqual(b.restore(a.snapshot()).value, 3)
        self.assertEqual(a.step('listener', 2), b.step('listener', 2))

    def test_strict_configuration(self):
        for cfg in ({'targets': True}, {'symbols': 0}, {'time_limit': 3}, {'channel': [0, 1, 2, 3]},
                    {'channel': (0, 1, 2, 2)}, {'channel': (0, 1, 2, True)}):
            with self.assertRaises(ValueError):
                CooperationConfig(**cfg)
        self.assertEqual(config_from_dict(config_to_dict(CooperationConfig())), CooperationConfig())

    def test_snapshot_rejection_is_atomic(self):
        env = CooperationEnv()
        env.reset(seed=7)
        before = env.snapshot()
        for bad in (replace(before, target=(before.target+1) % 4), replace(before, total_reward=True),
                    replace(before, role='listener'), replace(before, terminated=0),
                    replace(before, actions=(('listener', 0),)), replace(before, seed=True),
                    replace(before, config=CooperationConfig(symbols=2))):
            with self.assertRaises(ValueError):
                env.restore(bad)
            self.assertEqual(env.snapshot(), before)

    def test_strict_complete_json_consumption(self):
        env = CooperationEnv()
        env.reset(seed=0)
        with self.assertRaises(ValueError):
            snapshot_from_dict(snapshot_to_dict(env.snapshot()), complete=True)
        env.step('speaker', 1)
        env.step('listener', 0)
        row = snapshot_to_dict(env.snapshot())
        self.assertEqual(snapshot_from_dict(row, complete=True), env.snapshot())
        for mutate in ('target', 'reward', 'suffix', 'field', 'flag'):
            bad = deepcopy(row)
            if mutate == 'target': bad['target'] = (bad['target']+1) % 4
            elif mutate == 'reward': bad['total_reward'] ^= 1
            elif mutate == 'suffix': bad['actions'].append(['speaker', 0])
            elif mutate == 'field': bad['hidden'] = 0
            else: bad['terminated'] = 1
            with self.assertRaises(ValueError):
                snapshot_from_dict(bad, complete=True)

    def test_public_and_privileged_records_are_immutable(self):
        env = CooperationEnv()
        obs = env.reset(seed=0)
        with self.assertRaises(FrozenInstanceError):
            obs.value = 0
        with self.assertRaises(FrozenInstanceError):
            env.snapshot().target = 0


if __name__ == '__main__':
    unittest.main()
