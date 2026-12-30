"""T1 hand resource accounting and T2 deterministic native/kernel records."""
from dataclasses import asdict, replace
import copy
import json
import unittest

from rl_environments.budget import (BudgetEnv, snapshot_from_dict, validate_snapshot)
from rl_environments.budget_conformance import enumerate_kernel, verify_kernel


def environment(**changes):
    values = dict(values=(8, 2, 4), unit_costs=(1, 2, 1), refills=(0, 0, 2), budget=1)
    return BudgetEnv(**{**values, **changes})


class BudgetTests(unittest.TestCase):
    def test_hand_reward_cost_and_prefix_healing(self):
        env = environment()
        initial = env.reset(seed=17)
        self.assertEqual((initial.received, initial.spent, initial.balance), (1, 0, 1))
        first = env.step(2)
        self.assertEqual((first.reward, first.resource_cost, first.post_action_balance, first.violated), (8.0, 2, -1, True))
        second = env.step(0)
        self.assertEqual((second.post_action_balance, second.violated), (-1, True))
        self.assertEqual((second.observation.received, second.observation.balance), (3, 1))
        final = env.step(0)
        self.assertTrue(final.terminated)
        record = env.episode()
        self.assertEqual((record.reward, record.spent, record.received), (8.0, 2, 3))
        self.assertEqual((record.ever_violated, record.max_excess, record.prefix_excess), (True, 1, 2))
        self.assertGreaterEqual(final.observation.balance, 0)

    def test_public_observation_hides_future_and_budget_does_not_mask(self):
        env = environment(budget=0)
        obs = env.reset(seed=0)
        self.assertEqual(set(asdict(obs)), {"step", "remaining", "value", "unit_cost", "received", "spent", "balance"})
        self.assertEqual(env.action_mask(), (True, True, True))
        self.assertTrue(env.step(2).violated)
        self.assertEqual(env.action_mask(), (True, True, True))

    def test_half_full_and_zero_demand_costs_are_separate(self):
        env = BudgetEnv(values=(3, 0), unit_costs=(2, 3), budget=16)
        env.reset(seed=0)
        a, b = env.step(1), env.step(2)
        self.assertEqual((a.reward, a.resource_cost), (1.5, 2))
        self.assertEqual((b.reward, b.resource_cost), (0.0, 6))
        self.assertEqual(env.episode().spent, 8)

    def test_natural_end_precedes_equal_limit(self):
        env = environment(time_limit=3)
        env.reset(seed=0)
        for _ in range(3):
            result = env.step(0)
        self.assertTrue(result.terminated)
        self.assertFalse(result.truncated)
        self.assertEqual(env.action_mask(), (False,) * 3)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_truncation_does_not_credit_future_refill(self):
        env = environment(time_limit=2)
        env.reset(seed=0)
        env.step(0)
        result = env.step(0)
        self.assertTrue(result.truncated)
        self.assertFalse(result.terminated)
        self.assertEqual((result.observation.received, result.observation.value, result.observation.remaining), (1, 0, 1))

    def test_invalid_actions_and_seeds_are_atomic(self):
        env = environment()
        with self.assertRaises(RuntimeError):
            env.step(0)
        env.reset(seed=2)
        before = env.snapshot()
        for value in (True, 1.0, -1, 3, "1", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                env.step(value)
            self.assertEqual(env.snapshot(), before)
        for seed in (True, -1, 1.0, 2**63):
            with self.assertRaises(ValueError):
                env.reset(seed=seed)
            self.assertEqual(env.snapshot(), before)

    def test_configuration_types_lengths_and_bounds(self):
        for changes in ({"budget": True}, {"values": [8, 2, 4]}, {"unit_costs": (1, 2, 0)},
                        {"refills": (1, 0, 0)}, {"refills": (0, 1)}, {"time_limit": True},
                        {"values": (8, True, 4)}, {"budget": 17}, {"time_limit": 4}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                environment(**changes)

    def test_seed_replay_and_instance_isolation(self):
        a, b = environment(), environment()
        self.assertEqual(a.reset(seed=3), b.reset(seed=9))
        root = a.snapshot()
        a.step(1)
        self.assertEqual(b.snapshot().actions, ())
        expected = a.step(2)
        a.restore(root)
        a.step(1)
        self.assertEqual(a.step(2), expected)
        self.assertEqual(a.reset(seed=3), b.reset(seed=3))

    def test_snapshot_atomic_rejection_and_complete_requirement(self):
        env = environment()
        env.reset(seed=0)
        env.step(1)
        partial = env.snapshot()
        with self.assertRaises(RuntimeError):
            env.episode()
        with self.assertRaises(ValueError):
            validate_snapshot(partial, complete=True)
        for bad in (replace(partial, spent=2), replace(partial, received=9),
                    replace(partial, ever_violated=0), replace(partial, reward=4),
                    replace(partial, seed=True), replace(partial, actions=(True,))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                env.restore(bad)
            self.assertEqual(env.snapshot(), partial)
        other = environment(budget=2)
        other.reset(seed=0)
        with self.assertRaises(ValueError):
            env.restore(other.snapshot())
        self.assertEqual(env.snapshot(), partial)

    def test_snapshot_json_and_post_end_suffix(self):
        env = environment()
        env.reset(seed=0)
        for action in (2, 0, 0):
            env.step(action)
        source = env.episode()
        value = json.loads(json.dumps(asdict(source)))
        self.assertEqual(snapshot_from_dict(value, complete=True), source)
        value["spent"] = True
        with self.assertRaises(ValueError):
            snapshot_from_dict(value)
        with self.assertRaises(ValueError):
            validate_snapshot(replace(source, actions=source.actions + (0,)))

    def test_kernel_complete_reachable_states_and_tampering(self):
        config = BudgetEnv(values=(2, 4), unit_costs=(1, 1), budget=0).config
        kernel = enumerate_kernel(config)
        checked = verify_kernel(kernel)
        self.assertEqual((checked["states"], checked["transitions"]), (4, 12))
        for field in ("edge", "node", "missing", "alias"):
            bad = copy.deepcopy(kernel)
            if field == "edge":
                bad["edges"][0][4] += 1
            elif field == "node":
                bad["nodes"][0][2]["balance"] += 1
            elif field == "missing":
                bad["edges"].pop()
            else:
                bad["edges"][0][6] = 0
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_kernel(bad)

    def test_public_markov_state_despite_reward_and_violation_history(self):
        a = BudgetEnv(values=(2, 8, 4), unit_costs=(1, 1, 1), refills=(0, 2, 0), budget=1)
        b = BudgetEnv(**asdict(a.config))
        a.reset(seed=0)
        b.reset(seed=0)
        for action in (2, 0):
            a.step(action)
        for action in (0, 2):
            b.step(action)
        self.assertNotEqual(a.snapshot().reward, b.snapshot().reward)
        self.assertNotEqual(a.snapshot().ever_violated, b.snapshot().ever_violated)
        self.assertEqual(a.restore(a.snapshot()), b.restore(b.snapshot()))
        self.assertEqual(a.step(1), b.step(1))


if __name__ == "__main__":
    unittest.main()
