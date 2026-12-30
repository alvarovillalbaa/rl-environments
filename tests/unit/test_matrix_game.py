from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
import unittest
from rl_environments.matrix_game import MatrixConfig, MatrixGameEnv, snapshot_from_dict, snapshot_to_dict


class MatrixGameTests(unittest.TestCase):
    """T1 hand matrix outcomes and T2 role/prefix fixtures, without external services."""
    def test_all_pure_payoffs_are_zero_sum(self):
        for row in range(3):
            for col in range(3):
                env = MatrixGameEnv(); env.reset(seed=0)
                first = env.step('row', row)
                self.assertEqual((first.row_reward, first.column_reward), (0, 0))
                result = env.step('column', col)
                self.assertEqual(result.row_reward, env.config.payoffs[row][col])
                self.assertEqual(result.column_reward, -result.row_reward)
                self.assertTrue(result.terminated)
                self.assertFalse(result.truncated)

    def test_three_cycle(self):
        a = MatrixConfig().payoffs
        self.assertEqual((a[1][0], a[2][1], a[0][2]), (1, 1, 1))

    def test_first_commitment_is_hidden(self):
        observations = []
        for action in range(3):
            env = MatrixGameEnv(); env.reset(seed=17)
            observations.append(env.step('row', action).observation)
        self.assertEqual(len(set(observations)), 1)
        self.assertEqual(asdict(observations[0]), {'role': 'column', 'remaining': 1, 'step': 1})

    def test_masks_are_role_specific(self):
        env = MatrixGameEnv()
        self.assertEqual(env.action_mask('row'), (False,)*3)
        env.reset(seed=0)
        self.assertEqual(env.action_mask('column'), (False,)*3)
        env.step('row', 1)
        self.assertEqual(env.action_mask('row'), (False,)*3)
        self.assertEqual(env.action_mask('column'), (True,)*3)
        env.step('column', 2)
        self.assertEqual(env.action_mask('column'), (False,)*3)

    def test_wrong_role_and_invalid_action_are_atomic(self):
        env = MatrixGameEnv(); env.reset(seed=0); before = env.snapshot()
        for role, action in [('column', 0), ('other', 0), ('row', True), ('row', 1.0), ('row', -1), ('row', 3)]:
            with self.assertRaises(ValueError): env.step(role, action)
            self.assertEqual(env.snapshot(), before)

    def test_one_commitment_truncates_without_payoff(self):
        env = MatrixGameEnv(MatrixConfig(time_limit=1)); env.reset(seed=0)
        result = env.step('row', 2)
        self.assertEqual((result.row_reward, result.column_reward), (0, 0))
        self.assertTrue(result.truncated); self.assertFalse(result.terminated)
        self.assertEqual(result.observation.role, 'terminal')

    def test_final_commitment_takes_priority(self):
        env = MatrixGameEnv(); env.reset(seed=0); env.step('row', 0)
        result = env.step('column', 1)
        self.assertEqual(result.observation.remaining, 0)
        self.assertTrue(result.terminated); self.assertFalse(result.truncated)

    def test_reset_and_end_boundaries(self):
        env = MatrixGameEnv()
        with self.assertRaises(RuntimeError): env.step('row', 0)
        env.reset(seed=0); env.step('row', 0); env.step('column', 0)
        with self.assertRaises(RuntimeError): env.step('column', 0)
        self.assertEqual(env.reset(seed=0).step, 0)

    def test_seed_is_replay_identity_not_random_dynamics(self):
        values = []
        for seed in (0, 17):
            env = MatrixGameEnv(); env.reset(seed=seed); env.step('row', 2)
            values.append(env.step('column', 1))
        self.assertEqual(values[0], values[1])

    def test_cross_instance_restore_and_isolation(self):
        a, b = MatrixGameEnv(), MatrixGameEnv(); a.reset(seed=0); b.reset(seed=17)
        a.step('row', 1); b.restore(a.snapshot())
        self.assertEqual(a.step('column', 2), b.step('column', 2))
        a.reset(seed=3); self.assertEqual(len(b.snapshot().actions), 2)

    def test_strict_configuration(self):
        for cfg in ({'payoffs': [[0, 1], [-1, 0]]}, {'payoffs': ((0, 1),)},
                    {'payoffs': ((0, True), (0, 0))}, {'payoffs': ((0, 17), (0, 0))}, {'time_limit': True}):
            with self.assertRaises(ValueError): MatrixConfig(**cfg)

    def test_snapshot_forgery_is_atomic(self):
        env = MatrixGameEnv(); env.reset(seed=0); before = env.snapshot()
        for bad in (replace(before, row_reward=True), replace(before, column_reward=1), replace(before, role='column'),
                    replace(before, terminated=0), replace(before, actions=(('column', 0),)),
                    replace(before, config=MatrixConfig(time_limit=1))):
            with self.assertRaises(ValueError): env.restore(bad)
            self.assertEqual(env.snapshot(), before)

    def test_strict_complete_json(self):
        env = MatrixGameEnv(); env.reset(seed=0)
        with self.assertRaises(ValueError): snapshot_from_dict(snapshot_to_dict(env.snapshot()), complete=True)
        env.step('row', 0); env.step('column', 1); data = snapshot_to_dict(env.snapshot())
        self.assertEqual(snapshot_from_dict(data, complete=True), env.snapshot())
        for name in ('reward', 'role', 'suffix', 'extra'):
            bad = deepcopy(data)
            if name == 'reward': bad['column_reward'] = bad['row_reward']
            elif name == 'role': bad['role'] = 'row'
            elif name == 'suffix': bad['actions'].append(['row', 0])
            else: bad['hidden'] = 0
            with self.assertRaises(ValueError): snapshot_from_dict(bad, complete=True)

    def test_records_are_immutable(self):
        env = MatrixGameEnv(); obs = env.reset(seed=0)
        with self.assertRaises(FrozenInstanceError): obs.role = 'column'
        with self.assertRaises(FrozenInstanceError): env.snapshot().row_reward = 1


if __name__ == '__main__': unittest.main()
