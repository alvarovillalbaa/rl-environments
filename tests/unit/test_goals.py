"""T2 authored finite reward-goal controls; no external data or services."""

from copy import deepcopy
from dataclasses import replace
import json
import unittest

from rl_environments.goals import Compare, Deploy, GoalSnapshot, RewardGoal, RewardGoalEnv, demonstration, reward

OPTIONS = ((4, 0), (0, 4), (3, 2))


class GoalTests(unittest.TestCase):
    def env(self, goal=(2, 1), budget=2):
        e = RewardGoalEnv()
        e.reset(RewardGoal(goal), OPTIONS, budget)
        return e

    def test_all_comparison_answers(self):
        for x in range(4):
            for y in range(4):
                if not (x or y):
                    continue
                for a in ((i, j) for i in range(4) for j in range(4)):
                    for b in ((i, j) for i in range(4) for j in range(4)):
                        if a >= b:
                            continue
                        e = self.env((x, y), 1)
                        o, r = e.step(Compare(a, b))
                        d = x * (a[0] - b[0]) + y * (a[1] - b[1])
                        self.assertEqual((o.answer, r, o.remaining), ((d > 0) - (d < 0), 0, 0))

    def test_all_deployment_rewards_and_expert_ties(self):
        for x in range(4):
            for y in range(4):
                if x or y:
                    g = RewardGoal((x, y))
                    values = [x * a + y * b for a, b in OPTIONS]
                    self.assertEqual(demonstration(g, OPTIONS), values.index(max(values)))
                    for i, v in enumerate(values):
                        self.assertEqual(self.env((x, y)).step(Deploy(i))[1], v)
                        self.assertEqual(reward(g, OPTIONS[i]), v)

    def test_public_projection(self):
        a, b = self.env((1, 1)), self.env((3, 3))
        self.assertEqual(a.observation(), b.observation())
        self.assertEqual(set(a.observation().__dict__), {"routes", "remaining", "answer", "terminated"})
        self.assertEqual(a.step(Compare((1, 0), (0, 1)))[0], b.step(Compare((1, 0), (0, 1)))[0])

    def test_bad_parameters(self):
        for g in ((0, 0), (True, 1), (4, 1), [1, 1], (1,)):
            with self.assertRaises(ValueError):
                RewardGoal(g)
        for n in (-1, True, 121):
            with self.assertRaises(ValueError):
                self.env(budget=n)
        with self.assertRaises(ValueError):
            self.env().reset(RewardGoal((1, 1)), ((1, 1),) * 3, 0)

    def test_invalid_actions_are_atomic(self):
        e = self.env(budget=0)
        before = e.snapshot()
        for a in (Compare((1, 0), (0, 1)), 0, {"route": 0}):
            with self.assertRaises(ValueError):
                e.step(a)
            self.assertEqual(e.snapshot(), before)
        for x in (-1, True, 3):
            with self.assertRaises(ValueError):
                Deploy(x)

    def test_terminal_and_reset(self):
        e = self.env()
        self.assertTrue(e.step(Deploy(0))[0].terminated)
        with self.assertRaises(ValueError):
            e.step(Deploy(0))
        e.reset(RewardGoal((1, 2)), OPTIONS, 0)
        self.assertFalse(e.observation().terminated)
        self.assertEqual(e.snapshot().steps, ())

    def test_complete_prefix_roundtrip(self):
        e = self.env()
        e.step(Compare((3, 0), (0, 2)))
        e.step(Compare((0, 1), (1, 0)))
        e.step(Deploy(2))
        parsed = GoalSnapshot.from_dict(json.loads(json.dumps(e.snapshot().to_dict())))
        other = RewardGoalEnv()
        self.assertEqual(other.restore(parsed), e.observation())
        self.assertEqual(other.snapshot(), e.snapshot())

    def test_corrupted_prefixes(self):
        e = self.env()
        e.step(Compare((3, 0), (0, 2)))
        e.step(Deploy(2))
        raw = e.snapshot().to_dict()
        mutations = []
        for key, val in (("answer", 0), ("remaining", True), ("terminated", True)):
            d = deepcopy(raw); d["steps"][0]["observation"][key] = val; mutations.append(d)
        d = deepcopy(raw); d["steps"][1]["reward"] += 1; mutations.append(d)
        d = deepcopy(raw); d["steps"][0]["action"]["extra"] = 1; mutations.append(d)
        d = deepcopy(raw); d["goal"] = [1, 1]; mutations.append(d)
        for d in mutations:
            with self.assertRaises(ValueError):
                GoalSnapshot.from_dict(d)

    def test_failed_restore_is_atomic(self):
        e = self.env(); e.step(Deploy(1)); before = e.snapshot()
        bad = replace(before, query_budget=-1)
        with self.assertRaises(ValueError):
            e.restore(bad)
        self.assertEqual(e.snapshot(), before)

    def test_reset_required_and_comparison_validation(self):
        with self.assertRaises(ValueError):
            RewardGoalEnv().step(Deploy(0))
        for a, b in (((1, 1), (1, 1)), ((5, 0), (0, 1)), ([1, 0], (0, 1))):
            with self.assertRaises(ValueError):
                Compare(a, b)
