"""T2 authored routing dynamics, public feedback and prefix controls."""

from dataclasses import replace
import json
import unittest
from rl_environments.disruptions import DisruptionEnv, DisruptionSnapshot, DisruptionTask

PAYOFFS = (((4, 3), (8, -8), (12, -24)), ((4, 3), (10, -10), (16, -32)))


class DisruptionTests(unittest.TestCase):
    def env(self, weather=0):
        e = DisruptionEnv(); e.reset(DisruptionTask(PAYOFFS, weather)); return e

    def test_all_weather_action_paths(self):
        for w in range(8):
            for a in range(3):
                for b in range(3):
                    e = self.env(w)
                    for leg, action in enumerate((a, b)):
                        o, r = e.step(action)
                        self.assertEqual(r, PAYOFFS[leg][action][int(bool(w & (1 << action)))])
                        self.assertEqual((o.leg, o.last_route, o.last_blocked, o.terminated),
                                         (leg + 1, action, bool(w & (1 << action)), leg == 1))

    def test_public_projection_and_feedback(self):
        a, b = self.env(0), self.env(6)
        self.assertEqual(a.observation(), b.observation())
        self.assertEqual(set(a.observation().__dict__), {"payoffs", "leg", "last_route", "last_blocked", "terminated"})
        self.assertEqual(a.step(0), b.step(0))
        self.assertNotEqual(a.step(1), b.step(1))

    def test_persistent_weather(self):
        for w in range(8):
            for route in range(3):
                e = self.env(w); a, _ = e.step(route); b, _ = e.step(route)
                self.assertEqual(a.last_blocked, b.last_blocked)

    def test_invalid_tasks(self):
        for w in (-1, True, 8, "0"):
            with self.assertRaises(ValueError): DisruptionTask(PAYOFFS, w)
        for p in (list(PAYOFFS), PAYOFFS[:1], (((0, 1),) * 3,) * 2,
                  (((True, 0),) * 3,) * 2, (((65, 0),) * 3,) * 2):
            with self.assertRaises(ValueError): DisruptionTask(p, 0)

    def test_invalid_actions_atomic(self):
        e = self.env(); before = e.snapshot()
        for a in (-1, True, 3, 1.0, {"route": 0}):
            with self.assertRaises(ValueError): e.step(a)
            self.assertEqual(e.snapshot(), before)

    def test_reset_and_end(self):
        with self.assertRaises(ValueError): DisruptionEnv().step(0)
        e = self.env(); e.step(0); e.step(1)
        with self.assertRaises(ValueError): e.step(0)
        self.assertFalse(e.reset(DisruptionTask(PAYOFFS, 7)).terminated)
        self.assertEqual(e.snapshot().steps, ())

    def test_every_prefix_roundtrip(self):
        for w in range(8):
            e = self.env(w)
            for _ in range(3):
                raw = json.loads(json.dumps(e.snapshot().to_dict()))
                parsed = DisruptionSnapshot.from_dict(raw); other = DisruptionEnv()
                self.assertEqual(other.restore(parsed), e.observation())
                self.assertEqual(other.snapshot(), e.snapshot())
                if not e.observation().terminated: e.step(1)

    def test_restore_rejection_atomic(self):
        e = self.env(); e.step(1); before = e.snapshot()
        forged = replace(before, task=DisruptionTask(PAYOFFS, 2))
        with self.assertRaises(ValueError): e.restore(forged)
        self.assertEqual(e.snapshot(), before)
