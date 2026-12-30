"""Causal snapshot packets preserve exact fractional forecasts and seeded draws."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import json
import unittest

from rl_environments.causal import CausalDiscoveryEnv, CopyModel, Forecast, Probe
from rl_environments.snapshot_json import MAX_BYTES, snapshot_from_json, snapshot_to_json


MODEL = CopyModel((2, 2, None))
COST = Fraction(17, 997)
FORECAST = Forecast(((Fraction(1, 997), Fraction(0), Fraction(1)),
                     (Fraction(1), Fraction(1), Fraction(0))))


def environment(model=MODEL):
    return CausalDiscoveryEnv(model, experiment_budget=2, query_cost=COST, time_limit=2)


class CausalSnapshotJSONTests(unittest.TestCase):
    def test_every_lifecycle_state_round_trips_and_both_suffixes_match(self):
        env = environment()
        self.assertEqual(env.reset(7).transition, 0)
        start = env.snapshot()
        self.assertEqual(snapshot_from_json(snapshot_to_json(start)), start)
        first = env.step(Probe())
        self.assertEqual(first.observation.sample, (1, 1, 1))
        prefix = env.snapshot()
        raw = snapshot_to_json(prefix)

        for action, reward, terminated, truncated in (
            (Probe(), -COST, False, True),
            (FORECAST, Fraction(-1, 4 * 997**2), True, False),
        ):
            with self.subTest(action=action):
                cold = environment()
                restored = snapshot_from_json(raw)
                self.assertEqual(snapshot_to_json(restored), raw)
                self.assertEqual(cold.restore(restored), first.observation)
                result = cold.step(action)
                self.assertEqual((result.reward, result.terminated, result.truncated), (reward, terminated, truncated))
                expected_sample = (1, 1, 1) if terminated else (0, 0, 0)
                self.assertEqual(result.observation.sample, expected_sample)
                ending = cold.snapshot()
                self.assertEqual(ending.rng_state == prefix.rng_state, terminated)
                packet = snapshot_to_json(ending)
                self.assertEqual(snapshot_from_json(packet), ending)
                self.assertEqual(snapshot_to_json(snapshot_from_json(packet)), packet)
                self.assertEqual(json.loads(packet)["snapshot"]["query_cost"], [17, 997])
                if terminated:
                    action_record = json.loads(packet)["snapshot"]["actions"][-1]
                    self.assertEqual(action_record["probabilities"][0][0], [1, 997])
                cold.restore(snapshot_from_json(packet))
                self.assertFalse(any(cold.action_mask()))
                with self.assertRaises(RuntimeError):
                    cold.step(Probe())
        self.assertEqual(env.snapshot(), prefix)

    def test_codec_rejects_scalar_aliases_unreduced_pairs_and_unreachable_rng(self):
        env = environment()
        env.reset(7)
        env.step(Probe())
        saved = env.snapshot()
        prefix = json.loads(snapshot_to_json(saved))
        state = prefix["snapshot"]["rng_state"]
        changed_word = deepcopy(state)
        changed_word[1][2] ^= 1
        changed_index = deepcopy(state)
        changed_index[1][-1] = True
        for fields, reason in (
            ({"query_cost": [34, 1994]}, "reduced"),
            ({"query_cost": [True, 997]}, "fraction"),
            ({"query_cost": [1, 0]}, "fraction"),
            ({"rng_state": changed_word}, "RNG state disagrees"),
            ({"rng_state": changed_index}, "RNG state index"),
            ({"seed": 8}, "RNG state disagrees"),
            ({"actions": [{"kind": "probe", "node": 2, "value": 0}]}, "history is invalid"),
            ({"actions": [{"kind": "forecast", "probabilities": [[[0, 1]]]}]}, "forecast"),
            ({"actions": [{"kind": "probe", "node": None, "value": None, "reward": 0}]}, "probe"),
        ):
            with self.subTest(fields=list(fields), reason=reason), self.assertRaisesRegex(ValueError, reason):
                invalid = {"schema": prefix["schema"], "snapshot": {**prefix["snapshot"], **fields}}
                snapshot_from_json(json.dumps(invalid).encode())
        with self.assertRaisesRegex(ValueError, "RNG state index"):
            snapshot_to_json(replace(saved, rng_state=(3, (*saved.rng_state[1][:-1], True), None)))
        receiver = environment(CopyModel((None, None, None)))
        receiver.reset(9)
        previous = receiver.snapshot()
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            receiver.restore(snapshot_from_json(snapshot_to_json(saved)))
        self.assertEqual(receiver.snapshot(), previous)

    def test_maximum_native_probe_and_forecast_shape_fits_in_one_packet(self):
        model = CopyModel((None,) * 6)
        targets = tuple(Probe(node, bit) for node in range(6) for bit in (0, 1))
        env = CausalDiscoveryEnv(model, 64, query_nodes=(), targets=targets)
        env.reset(0)
        for _ in range(64):
            env.step(Probe())
        self.assertEqual(env.step(Forecast(((Fraction(1, 2),) * 6,) * 12)).reward, 0)
        saved = env.snapshot()
        packet = snapshot_to_json(saved)
        self.assertLessEqual(len(packet), MAX_BYTES)
        self.assertEqual(snapshot_from_json(packet), saved)
