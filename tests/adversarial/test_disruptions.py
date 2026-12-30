"""T2 forged native prefixes must reject without changing a live instance."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest
from rl_environments.disruptions import DisruptionEnv, DisruptionSnapshot, DisruptionTask


class DisruptionAbuseTests(unittest.TestCase):
    def raw(self):
        e = DisruptionEnv(); e.reset(DisruptionTask((((4, 3), (8, -8), (12, -24)),) * 2, 2))
        e.step(1); e.step(0); return e.snapshot().to_dict()

    def reject(self, raw):
        with self.assertRaises(ValueError): DisruptionSnapshot.from_dict(raw)

    def test_strict_boolean_integer_boundaries(self):
        for field, v in (("leg", True), ("last_route", True), ("last_blocked", 1), ("terminated", 0)):
            d = self.raw(); d['steps'][0]['observation'][field] = v; self.reject(d)
        d = self.raw(); d['steps'][1]['reward'] = True; self.reject(d)

    def test_no_omitted_reordered_or_post_terminal_steps(self):
        for change in ('omit', 'reverse', 'append'):
            d = self.raw()
            if change == 'omit': d['steps'].pop(0)
            elif change == 'reverse': d['steps'].reverse()
            else: d['steps'].append(deepcopy(d['steps'][-1]))
            self.reject(d)

    def test_wrong_task_reward_and_extra_fields(self):
        for change in ('weather', 'reward', 'extra', 'version'):
            d = self.raw()
            if change == 'weather': d['weather'] = 0
            elif change == 'reward': d['steps'][0]['reward'] += 1
            elif change == 'extra': d['steps'][0]['observation']['weather'] = 2
            else: d['version'] = 'disruption-route/v0'
            self.reject(d)

    def test_bad_reset_preserves_running_state(self):
        e = DisruptionEnv(); e.restore(DisruptionSnapshot.from_dict(self.raw())); before = e.snapshot()
        for task in (None, {}, 0):
            with self.assertRaises(ValueError): e.reset(task)
            self.assertEqual(e.snapshot(), before)

    def test_dictionary_reader_rejects_json_encoder_coercions(self):
        class Text(str):
            pass

        class ObservationDict(dict):
            pass

        for mutation in ("tuple_layout", "tuple_pair", "version_subclass", "field_subclass", "observation_subclass"):
            with self.subTest(mutation=mutation):
                raw = self.raw()
                frame = raw["steps"][0]
                if mutation == "tuple_layout":
                    frame["observation"]["payoffs"] = tuple(frame["observation"]["payoffs"])
                elif mutation == "tuple_pair":
                    row = frame["observation"]["payoffs"][0]
                    row[0] = tuple(row[0])
                elif mutation == "version_subclass":
                    raw["version"] = Text(raw["version"])
                elif mutation == "field_subclass":
                    frame["observation"][Text("leg")] = frame["observation"].pop("leg")
                else:
                    frame["observation"] = ObservationDict(frame["observation"])
                self.reject(raw)

    def test_typed_restore_rejects_non_native_frames_atomically(self):
        snapshot = DisruptionSnapshot.from_dict(self.raw())
        first, second = snapshot.steps
        route, observation, reward = second
        malformed = (
            replace(snapshot, task=SimpleNamespace(payoffs=snapshot.task.payoffs, weather=snapshot.task.weather)),
            replace(snapshot, steps=list(snapshot.steps)),
            replace(snapshot, steps=(first, list(second))),
            replace(snapshot, steps=(first, (route, replace(observation, payoffs=list(observation.payoffs)), reward))),
            replace(snapshot, steps=(first, (route, replace(observation, last_blocked=0), reward))),
            replace(snapshot, steps=(first, (route, observation, float(reward)))),
        )
        receiver = DisruptionEnv()
        receiver.reset(DisruptionTask(snapshot.task.payoffs, 7))
        receiver.step(2)
        before = receiver.snapshot()
        for index, forged in enumerate(malformed):
            with self.subTest(index=index), self.assertRaises(ValueError):
                receiver.restore(forged)
            self.assertEqual(receiver.snapshot(), before)
        receiver.step(2)
        self.assertTrue(receiver.observation().terminated)
