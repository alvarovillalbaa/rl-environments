"""T1 and T2 fixtures for the native snapshot JSON contract."""

from dataclasses import asdict, replace
from fractions import Fraction
import json
from math import copysign
import random
import unittest
from unittest.mock import patch

from rl_environments import DelayedChoiceEnv
from rl_environments import cooperation, information, matrix_game, maze
from rl_environments.budget import BudgetEnv
from rl_environments.disruptions import DisruptionEnv, DisruptionTask
from rl_environments.finite_tasks import FiniteTaskEnv
from rl_environments.goal_grid import GoalGridEnv, episode_from_dict
from rl_environments.resource_collection import Board, ResourceCollectionEnv
from rl_environments.snapshot_json import (
    MAX_BYTES,
    export_disruption_json,
    restore_disruption_json,
    snapshot_from_json,
    snapshot_to_json,
)


ROUTE_PAYOFFS = (((4, 3), (8, -8), (12, -24)),) * 2


class SnapshotJSONTests(unittest.TestCase):
    def test_maze_branches_at_the_final_move_and_round_trips_each_lifecycle_state(self):
        config = maze.MazeConfig(size=3, walls=(), start=(0, 0), goal=(0, 2), horizon=2)
        source = maze.MazeEnv(config)
        source.reset(seed=17)
        start = source.snapshot()
        self.assertEqual(snapshot_from_json(snapshot_to_json(start)), start)
        observed = source.step(1).observation
        prefix = source.snapshot()
        raw = snapshot_to_json(prefix)
        self.assertEqual(snapshot_from_json(raw), prefix)
        self.assertEqual(observed, maze.MazeObservation((0, 1), (0, 2), (True, False, False, False), 1))

        for action, position, reward, total, terminated, truncated in (
            (1, (0, 2), 1.0, 0.99, True, False),
            (0, (0, 1), -0.01, -0.02, False, True),
        ):
            with self.subTest(action=action):
                receiver = maze.MazeEnv(config)
                self.assertEqual(receiver.restore(snapshot_from_json(raw)), observed)
                result = receiver.step(action)
                self.assertEqual((result.observation.position, result.observation.remaining,
                                  result.collided, result.reward, result.terminated, result.truncated),
                                 (position, 0, action == 0, reward, terminated, truncated))
                ending = receiver.episode()
                self.assertEqual(ending.total_reward, total)
                ended = snapshot_to_json(ending)
                self.assertEqual(snapshot_from_json(ended), ending)
                self.assertEqual(snapshot_to_json(snapshot_from_json(ended)), ended)
                receiver.restore(snapshot_from_json(ended))
                self.assertEqual(receiver.action_mask(), (False,) * 4)
                with self.assertRaises(RuntimeError):
                    receiver.step(1)
        self.assertEqual(source.snapshot(), prefix)

    def test_maze_codec_rejects_inconsistent_prefixes_and_checks_receiving_config(self):
        config = maze.MazeConfig(size=3, walls=(), start=(0, 0), goal=(0, 2), horizon=2)
        source = maze.MazeEnv(config)
        source.reset(seed=17)
        source.step(1)
        prefix = source.snapshot()
        for forged in (replace(prefix, actions=(True,)), replace(prefix, position=(0, 0)),
                       replace(prefix, total_reward=0.0), replace(prefix, terminated=True)):
            with self.subTest(forged=forged), self.assertRaises(ValueError):
                snapshot_to_json(forged)

        packet = snapshot_to_json(prefix)
        for changed in ({"actions": [1, 1, 0]}, {"actions": [True]}, {"position": ["0", 1]},
                        {"total_reward": 0.0}, {"certificate": {}}, {"config": {"size": 3}}):
            record = json.loads(packet)
            record["snapshot"].update(changed)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                snapshot_from_json(json.dumps(record).encode())

        receiver = maze.MazeEnv(replace(config, walls=((2, 2),)))
        receiver.reset(seed=18)
        before = receiver.snapshot()
        with self.assertRaisesRegex(ValueError, "another task"):
            receiver.restore(snapshot_from_json(packet))
        self.assertEqual(receiver.snapshot(), before)

    def test_information_resume_keeps_probe_counters_when_last_observations_match(self):
        configuration = information.InformationConfig(Fraction(4, 5), Fraction(3, 4), noise_values=1, horizon=4)
        packets, public = [], []
        for actions in ((0, 1), (1, 1)):
            env = information.InformationEnv(configuration)
            env.reset(seed=7214842134910102395)
            snapshot = env.snapshot()
            self.assertEqual(snapshot_from_json(snapshot_to_json(snapshot)), snapshot)
            for action in actions:
                step = env.step(action)
            public.append(step.observation)
            packets.append(snapshot_to_json(env.snapshot()))
        self.assertEqual(public, [information.InformationObservation("tv", 0, 2, 2)] * 2)
        self.assertNotEqual(*packets)

        cases = ((packets[0], 1, 2, (1, True, False)), (packets[1], 0, 1, (0, False, True)))
        for packet, expected_probe, final_action, ending in cases:
            saved = snapshot_from_json(packet)
            self.assertEqual(snapshot_to_json(saved), packet)
            receiver = information.InformationEnv(configuration)
            self.assertEqual(receiver.restore(saved), public[0])
            self.assertEqual(receiver.step(0).observation.value, expected_probe)
            final = receiver.step(final_action)
            self.assertEqual((final.reward, final.terminated, final.truncated), ending)
            snapshot = receiver.snapshot()
            restored = snapshot_from_json(snapshot_to_json(snapshot))
            self.assertEqual(restored, snapshot)
            receiver.restore(restored)
            self.assertEqual(receiver.action_mask(), (False,) * 4)
            with self.assertRaises(RuntimeError):
                receiver.step(0)

    def test_information_codec_rejects_unreduced_probabilities_and_forged_history(self):
        source = information.InformationEnv()
        source.reset(seed=9)
        source.step(1)
        snapshot = source.snapshot()
        packet = snapshot_to_json(snapshot)
        for changed in (replace(snapshot, target=1 - snapshot.target), replace(snapshot, actions=(True,)),
                        replace(snapshot, total_reward=True)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                snapshot_to_json(changed)
        for original, replacement in ((b'"prior_zero":[1,2]', b'"prior_zero":[2,4]'),
                                      (b'"actions":[1]', b'"actions":[true]'),
                                      (b'"actions":[1]', b'"actions":[2,1]'),
                                      (b'"total_reward":0', b'"total_reward":1'),
                                      (b'"noise_values":256', b'"noise_values":256,"noise_values":1')):
            changed = packet.replace(original, replacement)
            self.assertNotEqual(packet, changed)
            with self.subTest(changed=replacement), self.assertRaises(ValueError):
                snapshot_from_json(changed)

        receiver = information.InformationEnv(information.InformationConfig(horizon=4))
        receiver.reset(seed=10)
        before = receiver.snapshot()
        with self.assertRaisesRegex(ValueError, "another task"):
            receiver.restore(snapshot_from_json(packet))
        self.assertEqual(receiver.snapshot(), before)

    def test_two_actor_snapshots_round_trip_at_reset_prefix_and_both_endings(self):
        for module, config_type, game, roles in (
            (matrix_game, matrix_game.MatrixConfig, matrix_game.MatrixGameEnv, ("row", "column")),
            (cooperation, cooperation.CooperationConfig, cooperation.CooperationEnv, ("speaker", "listener")),
        ):
            for limit in (1, 2):
                config = config_type(time_limit=limit)
                live, cold = game(config), game(config)
                observation = live.reset(seed=17)
                for step in range(limit + 1):
                    with self.subTest(version=module.VERSION, limit=limit, step=step):
                        record = live.snapshot()
                        packet = snapshot_to_json(record)
                        decoded = snapshot_from_json(packet)
                        self.assertIs(type(decoded), type(record))
                        self.assertEqual(module.snapshot_to_dict(decoded), module.snapshot_to_dict(record))
                        self.assertEqual(snapshot_to_json(decoded), packet)
                        self.assertEqual(cold.restore(decoded), observation)
                        for role in roles:
                            self.assertEqual(cold.action_mask(role), live.action_mask(role))
                        if step < limit:
                            result = live.step(roles[step], step)
                            self.assertEqual(cold.step(roles[step], step), result)
                            observation = result.observation
                self.assertEqual((cold.snapshot().terminated, cold.snapshot().truncated), (limit == 2, limit == 1))
                self.assertTrue(all(not any(cold.action_mask(role)) for role in roles))
                with self.assertRaises(RuntimeError):
                    cold.step(roles[-1], 0)

    def test_two_actor_codec_replays_hidden_state_and_checks_exact_fields(self):
        class VersionAlias(str):
            pass

        matrix = matrix_game.MatrixGameEnv()
        matrix.reset(seed=17)
        matrix.step("row", 0)
        message = cooperation.CooperationEnv(cooperation.CooperationConfig(symbols=2, channel=(1, 0)))
        message.reset(seed=17)
        message.step("speaker", 0)
        for record, changes, config_change in (
            (matrix.snapshot(), ({"row_reward": 1}, {"column_reward": False}, {"actions": (("row", False),)},
                                 {"actions": (("column", 0),)}, {"terminated": True}), ("payoffs", [0, 0])),
            (message.snapshot(), ({"target": (message.snapshot().target + 1) % 4}, {"value": 0},
                                  {"total_reward": True}, {"actions": (("listener", 0),)},
                                  {"truncated": True}), ("channel", [0, 0])),
        ):
            with self.subTest(version=record.version):
                packet = snapshot_to_json(record)
                for edit in changes:
                    invalid = replace(record, **edit)
                    with self.subTest(edit=edit):
                        with self.assertRaises(ValueError):
                            snapshot_to_json(invalid)
                        body = {**json.loads(packet), "snapshot": asdict(invalid)}
                        with self.assertRaises(ValueError):
                            snapshot_from_json(json.dumps(body).encode())
                with self.assertRaises(ValueError):
                    snapshot_to_json(replace(record, version=VersionAlias(record.version)))
                with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
                    snapshot_from_json(packet.replace(b'"seed":17', b'"seed":17,"seed":17'))
                field, bad_value = config_change
                body = json.loads(packet)
                body["snapshot"]["config"][field] = bad_value
                with self.assertRaises(ValueError):
                    snapshot_from_json(json.dumps(body).encode())
                body = json.loads(packet)
                body["snapshot"]["actions"] = ["wrong"]
                with self.assertRaises(ValueError):
                    snapshot_from_json(json.dumps(body).encode())
                body = json.loads(packet)
                body["snapshot"]["config"]["extra"] = False
                with self.assertRaises(ValueError):
                    snapshot_from_json(json.dumps(body).encode())

    def test_two_actor_restore_checks_environment_configuration_atomically(self):
        for game, native_config, other_config, first, error in (
            (matrix_game.MatrixGameEnv, matrix_game.MatrixConfig(),
             matrix_game.MatrixConfig(((0, 1, -1), (-1, 0, 1), (1, -1, 0))), "row", "another game"),
            (cooperation.CooperationEnv, cooperation.CooperationConfig(symbols=2),
             cooperation.CooperationConfig(symbols=2, channel=(1, 0)), "speaker", "another task"),
        ):
            with self.subTest(role=first):
                live, cold = game(native_config), game(other_config)
                live.reset(seed=17)
                live.step(first, 0)
                packet = snapshot_to_json(live.snapshot())
                cold.reset(seed=23)
                before = cold.snapshot()
                with self.assertRaisesRegex(ValueError, error):
                    cold.restore(snapshot_from_json(packet))
                self.assertEqual(cold.snapshot(), before)

    def test_resource_collection_preserves_ordered_mask_and_final_pickup(self):
        board = Board(3, 2, 3, (), ((2, 0, 1), (1, 0, 0)))
        source = ResourceCollectionEnv(board)
        source.reset(seed=17, start=(0, 0))
        for action, expected in ((None, None), (0, (1, 0)), (4, (0, 0)), (0, (0, 1))):
            with self.subTest(action=action):
                if action is not None:
                    self.assertEqual(source.step(action).features, expected)
                snapshot = source.snapshot()
                packet = snapshot_to_json(snapshot)
                decoded = snapshot_from_json(packet)
                self.assertEqual(decoded, snapshot)
                self.assertEqual(snapshot_to_json(decoded), packet)
                cold = ResourceCollectionEnv(board)
                self.assertEqual(cold.restore(decoded), snapshot.observation)
                self.assertEqual(cold.action_mask(), source.action_mask())
                if len(snapshot.actions) == 1:
                    self.assertEqual(cold.snapshot().observation.collected, 2)
                    self.assertEqual(cold.step(4).features, (0, 0))
                    final = cold.step(0)
                    self.assertEqual((final.features, final.terminated, final.truncated), ((0, 1), True, False))
        self.assertEqual(cold.action_mask(), (False,) * 5)
        with self.assertRaises(RuntimeError):
            cold.step(4)

    def test_resource_collection_rejects_unreachable_snapshots_and_type_aliases(self):
        board = Board(3, 2, 3, (), ((2, 0, 1), (1, 0, 0)))
        source = ResourceCollectionEnv(board)
        source.reset(seed=17, start=(0, 0))
        source.step(0)
        original = source.snapshot()
        packet = snapshot_to_json(original)
        for altered in (
                replace(original, seed=True),
                replace(original, actions=(False,)),
                replace(original, actions=(0, 4, 4, 4)),
                replace(original, observation=replace(original.observation, collected=0)),
                replace(original, observation=replace(original.observation, collected=2.0)),
                replace(original, observation=replace(original.observation, remaining=True)),
                replace(original, observation=replace(original.observation, position=(True, 0))),
                replace(original, observation=replace(original.observation, position=(0, 0))),
        ):
            with self.subTest(altered=altered):
                with self.assertRaises(ValueError):
                    snapshot_to_json(altered)
                body = {**json.loads(packet), "snapshot": asdict(altered)}
                with self.assertRaises(ValueError):
                    snapshot_from_json(json.dumps(body).encode())
        for field, value in (("walls", [[]]), ("items", [[2, 0, True], [1, 0, 0]]), ("horizon", 3.0),
                             ("items", list(reversed(json.loads(packet)["snapshot"]["board"]["items"])))):
            with self.subTest(field=field, value=value):
                body = json.loads(packet)
                body["snapshot"]["board"][field] = value
                with self.assertRaises(ValueError):
                    snapshot_from_json(json.dumps(body).encode())
        for field in ("board", "observation"):
            body = json.loads(packet)
            body["snapshot"][field]["extra"] = None
            with self.assertRaises(ValueError):
                snapshot_from_json(json.dumps(body).encode())
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            snapshot_from_json(packet.replace(b'"collected":2', b'"collected":2,"collected":2'))

        for other in (replace(board, items=board.items[::-1]), replace(board, walls=((1, 1),)),
                      replace(board, horizon=4)):
            cold = ResourceCollectionEnv(other)
            cold.reset(seed=11, start=(0, 0))
            before = cold.snapshot()
            with self.assertRaisesRegex(ValueError, "board mismatch"):
                cold.restore(snapshot_from_json(packet))
            self.assertEqual(cold.snapshot(), before)
        self.assertEqual(source.snapshot(), original)

    def test_resource_budget_json_preserves_refill_history_and_both_endings(self):
        for limit, end in ((None, (True, False)), (2, (False, True)), (3, (True, False))):
            with self.subTest(limit=limit):
                settings = dict(values=(8, 4, 6), unit_costs=(1, 1, 1), budget=1, refills=(0, 3, 0),
                                time_limit=limit)
                source = BudgetEnv(**settings)
                source.reset(seed=17)
                actions = (2, 0, 2)[:limit]
                for action in (None, *actions):
                    if action is not None:
                        source.step(action)
                    original = source.snapshot()
                    raw = snapshot_to_json(original)
                    saved = snapshot_from_json(raw)
                    self.assertEqual(saved, original)
                    self.assertEqual(snapshot_to_json(saved), raw)
                    cold = BudgetEnv(**settings)
                    observation = cold.restore(saved)
                    self.assertEqual((observation.spent, observation.received), (original.spent, original.received))
                    self.assertEqual(cold.snapshot(), original)
                self.assertEqual((original.terminated, original.truncated), end)
                self.assertEqual((original.ever_violated, original.max_excess, original.prefix_excess),
                                 (True, 1, 1))
                self.assertEqual(cold.action_mask(), (False,) * 3)
                with self.assertRaises(RuntimeError):
                    cold.step(0)

    def test_resource_budget_json_checks_native_prefix_and_types(self):
        source = BudgetEnv(values=(8, 4), unit_costs=(1, 1), budget=1, refills=(0, 3))
        source.reset(seed=17)
        source.step(2)
        original = source.snapshot()
        raw = snapshot_to_json(original)
        for changes in ({"max_excess": 0}, {"prefix_excess": True}, {"received": 1},
                        {"reward": 8}, {"ever_violated": False}, {"actions": (False,)}):
            with self.subTest(changes=changes):
                forged = replace(original, **changes)
                with self.assertRaises(ValueError):
                    snapshot_to_json(forged)
                packet = {"schema": json.loads(raw)["schema"], "snapshot": asdict(forged)}
                with self.assertRaises(ValueError):
                    snapshot_from_json(json.dumps(packet).encode())
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            snapshot_from_json(raw.replace(b'"spent":2', b'"spent":2,"spent":2'))
        receiver = BudgetEnv(values=(8, 4), unit_costs=(1, 1), budget=1, refills=(0, 2))
        receiver.reset(seed=29)
        before = receiver.snapshot()
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            receiver.restore(snapshot_from_json(raw))
        self.assertEqual(receiver.snapshot(), before)
        self.assertEqual(source.snapshot(), original)

    def test_decimal_tokens_cannot_turn_a_nonzero_budget_reward_into_zero(self):
        source = BudgetEnv(values=(8, 4), unit_costs=(1, 1), budget=1, refills=(0, 3))
        source.reset(seed=17)
        source.step(0)
        original = source.snapshot()
        packet = snapshot_to_json(original)
        self.assertEqual(packet.count(b'"reward":0.0'), 1)
        for token in (b"0.000", b"0.000E-999", b"0e309"):
            with self.subTest(token=token):
                decoded = snapshot_from_json(packet.replace(b'"reward":0.0', b'"reward":' + token))
                self.assertEqual(decoded, original)
                self.assertEqual(snapshot_to_json(decoded), packet)
        for token in (b"2e-324", b"-2e-324", b"0.001E-400"):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "number underflows to zero"):
                snapshot_from_json(packet.replace(b'"reward":0.0', b'"reward":' + token))
        for token in (b"1e309", b"-1E309"):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "numbers must be finite"):
                snapshot_from_json(packet.replace(b'"reward":0.0', b'"reward":' + token))

    def test_goal_grid_prefix_and_both_endings_survive_json(self):
        producer = GoalGridEnv(goal=(2, 0), horizon=2)
        producer.reset(seed=17)
        root = producer.snapshot()
        producer.step(0)
        prefix = producer.snapshot()
        transport = json.loads(json.dumps(asdict(prefix)))
        with self.assertRaisesRegex(ValueError, "complete episode required"):
            episode_from_dict(transport)
        for snapshot in (root, prefix):
            packet = snapshot_to_json(snapshot)
            self.assertEqual(snapshot_from_json(packet), snapshot)
            self.assertEqual(snapshot_to_json(snapshot_from_json(packet)), packet)
        packet = snapshot_to_json(prefix)
        for action, outcome in ((0, (1.0, True, False)), (4, (0.0, False, True))):
            with self.subTest(action=action):
                receiver = GoalGridEnv(goal=(2, 0), horizon=2)
                restored = receiver.restore(snapshot_from_json(packet))
                self.assertEqual((restored.position, restored.remaining), ((1, 0), 1))
                result = receiver.step(action)
                self.assertEqual((result.reward, result.terminated, result.truncated), outcome)
                ended = snapshot_from_json(snapshot_to_json(receiver.episode()))
                receiver.restore(ended)
                self.assertEqual(receiver.action_mask(), (False,) * 5)
                with self.assertRaises(RuntimeError):
                    receiver.step(action)

    def test_goal_grid_rejects_impossible_prefixes_and_cross_task_restore(self):
        producer = GoalGridEnv(goal=(2, 0), horizon=2)
        producer.reset(seed=17)
        producer.step(0)
        prefix = producer.snapshot()
        good = snapshot_to_json(prefix)
        for invalid in (replace(prefix, states=((0, 0), (0, 1))),
                        replace(prefix, actions=(False,)), replace(prefix, terminated=True)):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    snapshot_to_json(invalid)
                body = {**json.loads(good), "snapshot": asdict(invalid)}
                with self.assertRaises(ValueError):
                    snapshot_from_json(json.dumps(body).encode())
        with self.assertRaises(ValueError):
            snapshot_to_json(replace(prefix, states=([0, 0], (1, 0))))
        early = GoalGridEnv(goal=(1, 0), horizon=2)
        early.reset(seed=17)
        early.step(0)
        suffix = json.loads(snapshot_to_json(early.episode()))
        suffix["snapshot"]["actions"].append(4)
        suffix["snapshot"]["states"].append([1, 0])
        with self.assertRaisesRegex(ValueError, "actions after episode end"):
            snapshot_from_json(json.dumps(suffix).encode())
        for settings in ({"goal": (1, 1), "horizon": 2}, {"goal": (2, 0), "horizon": 3}):
            with self.subTest(settings=settings):
                other = GoalGridEnv(**settings)
                other.reset(seed=3)
                other.step(4)
                before = other.snapshot()
                with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                    other.restore(snapshot_from_json(good))
                self.assertEqual(other.snapshot(), before)

    def test_delayed_choice_preserves_rng_for_both_cold_branches(self):
        for first in (0, 1):
            original = DelayedChoiceEnv()
            original.reset(50000)
            original.step(first)
            packet = snapshot_to_json(original.snapshot())
            self.assertEqual(snapshot_to_json(snapshot_from_json(packet)), packet)
            cold = DelayedChoiceEnv()
            cold.restore(snapshot_from_json(packet))
            self.assertEqual(cold.snapshot(), original.snapshot())
            for action in (1, 0, 1):
                resumed = cold.step(action)
                self.assertEqual(resumed, original.step(action))
            self.assertEqual(resumed.reward, float(first))
            self.assertEqual(cold.snapshot(), original.snapshot())

    def test_replayed_ended_snapshot_stays_ended(self):
        for task, steps, limit in (("chain", (1, 1), 2), ("switch", (0, 1), 2), ("switch", (0,), 1)):
            with self.subTest(task=task, steps=steps):
                original = FiniteTaskEnv(task, limit)
                original.reset(0)
                for action in steps:
                    original.step(action)
                saved = snapshot_from_json(snapshot_to_json(original.snapshot()))
                cold = FiniteTaskEnv(task, limit)
                cold.restore(saved)
                self.assertEqual(cold.action_mask(), (False, False))
                for action in (0, 1):
                    with self.assertRaises(RuntimeError):
                        cold.step(action)
                    self.assertEqual(cold.snapshot(), saved)

    def test_rejections_cover_envelope_and_native_reachability(self):
        env = FiniteTaskEnv("switch", 4)
        env.reset(0)
        packet = snapshot_to_json(env.snapshot())
        for invalid in (b"", b"\xff", b"[]", b"[" * 1500, packet + b"null", packet + b" " * MAX_BYTES,
                        packet.replace(b'"schema":', b'"schema":"wrong","schema":', 1),
                        packet.replace(b'"elapsed":0', b'"elapsed":0,"elapsed":0', 1),
                        packet.replace(b"snapshot-json/v1", b"snapshot-json/v2"),
                        packet.replace(b"switch/v1", b"switch/v2"),
                        packet.replace(b'"elapsed":0', b'"elapsed":false'),
                        packet.replace(b'"time_limit":4', b'"time_limit":4.0'),
                        packet.replace(b'"state":"off"', b'"state":"on"'),
                        packet.replace(b'"ended":false', b'"ended":true')):
            with self.subTest(packet=invalid[:50]), self.assertRaises(ValueError):
                snapshot_from_json(invalid)
        with self.assertRaises(ValueError):
            snapshot_to_json(replace(env.snapshot(), elapsed=1))

    def test_rng_state_types_are_exact(self):
        source = DelayedChoiceEnv()
        source.reset(2)
        original = snapshot_to_json(source.snapshot())
        for field, value in (("rng_state", [2, [0] * 625, None]), ("rng_state", [3, [0] * 624, None]),
                             ("rng_state", [3, [True] + [0] * 624, None]),
                             ("rng_state", [3, [0] * 624 + [625], None]),
                             ("rng_state", [3, [0] * 625, float("inf")]),
                             ("success_probabilities", [True, 0.8]), ("step", 1.0), ("choice", False)):
            altered = json.loads(original)
            altered["snapshot"][field] = value
            with self.subTest(field=field, value=str(value)[:20]), self.assertRaises(ValueError):
                snapshot_from_json(json.dumps(altered).encode())

    def test_native_rng_cache_round_trips(self):
        env = DelayedChoiceEnv()
        env.reset(9)
        rng = random.Random(9)
        rng.gauss(0, 1)
        saved = replace(env.snapshot(), rng_state=rng.getstate())
        self.assertEqual(snapshot_from_json(snapshot_to_json(saved)), saved)

    def test_encoder_requires_native_tuples_and_decoder_normalizes_wire_arrays(self):
        env = DelayedChoiceEnv(success_probabilities=(0, 1))
        env.reset(1)
        saved = env.snapshot()
        version, words, gaussian = saved.rng_state
        for invalid in (replace(saved, rng_state=(version, list(words), gaussian)),
                        replace(saved, rng_state=[version, words, gaussian]),
                        replace(saved, success_probabilities=(0, 1))):
            with self.subTest(field=type(invalid.rng_state)), self.assertRaises(ValueError):
                snapshot_to_json(invalid)
        wire = json.loads(snapshot_to_json(saved))
        wire["snapshot"]["success_probabilities"] = [0, 1]
        restored = snapshot_from_json(json.dumps(wire).encode())
        self.assertEqual(restored, saved)
        self.assertIs(type(restored.rng_state[1]), tuple)
        self.assertEqual(snapshot_to_json(restored), snapshot_to_json(saved))

    def test_delayed_choice_json_preserves_subnormal_probability_and_signed_zero(self):
        smallest = float.fromhex("0x0.0000000000001p-1022")
        source = DelayedChoiceEnv(success_probabilities=(smallest, -0.0))
        observed = source.reset(seed=17)
        packet = snapshot_to_json(source.snapshot())
        self.assertEqual(packet.count(b'"success_probabilities":[5e-324,-0.0]'), 1)
        alternate = packet.replace(b'"success_probabilities":[5e-324,-0.0]',
                                   b'"success_probabilities":[3e-324,-0e-999]')
        decoded = snapshot_from_json(alternate)
        self.assertEqual(decoded.success_probabilities, (smallest, 0.0))
        self.assertEqual(copysign(1.0, decoded.success_probabilities[1]), -1.0)
        self.assertEqual(snapshot_to_json(decoded), packet)
        receiver = DelayedChoiceEnv(success_probabilities=(smallest, -0.0))
        self.assertEqual(receiver.restore(decoded), observed)

    def test_all_zero_generator_is_rejected_by_both_json_directions(self):
        source = DelayedChoiceEnv()
        source.reset(50000)
        saved = source.snapshot()
        wire = json.loads(snapshot_to_json(saved))
        for first_word in (0, 2**31 - 1):
            for index in (0, 624):
                state = (first_word,) + (0,) * 623 + (index,)
                with self.subTest(first_word=first_word, index=index):
                    native = replace(saved, rng_state=(3, state, None))
                    wire["snapshot"]["rng_state"] = [3, list(state), None]
                    with self.assertRaisesRegex(ValueError, "all-zero"):
                        snapshot_to_json(native)
                    with self.assertRaisesRegex(ValueError, "all-zero"):
                        snapshot_from_json(json.dumps(wire).encode())
        self.assertEqual(source.snapshot(), saved)

    def test_decoding_never_changes_the_receiving_configuration(self):
        source = DelayedChoiceEnv(time_limit=2)
        target = DelayedChoiceEnv(time_limit=3)
        source.reset(9)
        target.reset(3)
        target.step(1)
        before = target.snapshot()
        packet = snapshot_to_json(source.snapshot())
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            target.restore(snapshot_from_json(packet))
        self.assertEqual(target.snapshot(), before)

    def test_disruption_transport_replays_each_lifecycle(self):
        for prefix, suffix in (((), (1, 0)), ((1,), (0,)), ((1, 0), ())):
            with self.subTest(prefix=prefix):
                source = DisruptionEnv()
                source.reset(DisruptionTask(ROUTE_PAYOFFS, 2))
                for action in prefix:
                    source.step(action)
                native = source.snapshot()
                packet = snapshot_to_json(native)
                self.assertEqual(json.loads(packet)["snapshot"], native.to_dict())
                restored = snapshot_from_json(packet)
                self.assertEqual(snapshot_to_json(restored), packet)
                cold = DisruptionEnv()
                cold.restore(restored)
                self.assertEqual(cold.observation(), source.observation())
                for action in suffix:
                    self.assertEqual(cold.step(action), source.step(action))
                self.assertEqual(cold.snapshot(), source.snapshot())
                self.assertTrue(cold.observation().terminated)
                with self.assertRaises(ValueError):
                    cold.step(0)
                self.assertEqual(cold.snapshot(), source.snapshot())

    def test_disruption_encoder_validates_native_shapes_before_serialization(self):
        env = DisruptionEnv()
        env.reset(DisruptionTask(ROUTE_PAYOFFS, 2))
        env.step(1)
        valid = env.snapshot()
        action, observation, reward = valid.steps[0]
        for forged in (replace(valid, steps=list(valid.steps)),
                       replace(valid, steps=((action, replace(observation, last_blocked=1), reward),))):
            with self.assertRaises(ValueError):
                snapshot_to_json(forged)
        self.assertEqual(env.snapshot(), valid)

    def test_disruption_decoder_rejects_duplicate_fields_and_impossible_frames(self):
        env = DisruptionEnv()
        env.reset(DisruptionTask(ROUTE_PAYOFFS, 2))
        env.step(1)
        packet = snapshot_to_json(env.snapshot())
        for forged in (packet.replace(b'"weather":2', b'"weather":2,"weather":2'),
                       packet.replace(b'"weather":2', b'"weather":0'),
                       packet.replace(b'"last_blocked":true', b'"last_blocked":1'),
                       packet.replace(b'"reward":-8', b'"reward":-8.0')):
            with self.assertRaises(ValueError):
                snapshot_from_json(forged)

    def test_disruption_direct_restore_replays_each_frame_once(self):
        for prefix in ((), (1,), (1, 0)):
            with self.subTest(prefix=prefix):
                source, receiver = DisruptionEnv(), DisruptionEnv()
                source.reset(DisruptionTask(ROUTE_PAYOFFS, 2))
                receiver.reset(DisruptionTask(ROUTE_PAYOFFS, 7))
                receiver.step(2)
                for route in prefix:
                    source.step(route)
                packet = snapshot_to_json(source.snapshot())
                calls = []
                original = DisruptionEnv.step

                def counted(env, action):
                    calls.append(action)
                    return original(env, action)

                with patch.object(DisruptionEnv, "step", counted):
                    public = restore_disruption_json(receiver, packet)
                self.assertEqual(calls, list(prefix))
                self.assertEqual(public, source.observation())
                self.assertEqual(receiver.snapshot(), source.snapshot())

    def test_disruption_direct_restore_rejects_late_frames_atomically(self):
        source, receiver = DisruptionEnv(), DisruptionEnv()
        source.reset(DisruptionTask(ROUTE_PAYOFFS, 2))
        source.step(1)
        source.step(0)
        receiver.reset(DisruptionTask(ROUTE_PAYOFFS, 7))
        receiver.step(2)
        prior = receiver.snapshot()
        packet = snapshot_to_json(source.snapshot())
        chain = FiniteTaskEnv("chain")
        chain.reset(1)
        for bad in (packet.replace(b'"reward":4', b'"reward":3'),
                    packet.replace(b'"weather":2', b'"weather":2,"weather":2'),
                    snapshot_to_json(chain.snapshot())):
            with self.assertRaises(ValueError):
                restore_disruption_json(receiver, bad)
            self.assertEqual(receiver.snapshot(), prior)
        self.assertEqual(receiver.step(2)[1], -24)

    def test_disruption_live_export_matches_checked_snapshot_at_every_prefix(self):
        source = DisruptionEnv()
        source.reset(DisruptionTask(ROUTE_PAYOFFS, 2))
        for depth in range(3):
            with self.subTest(depth=depth):
                native = source.snapshot()
                expected = snapshot_to_json(native)
                with patch.object(DisruptionEnv, "step", side_effect=AssertionError("export replayed a frame")):
                    raw = export_disruption_json(source)
                self.assertEqual(raw, expected)
                self.assertEqual(source.snapshot(), native)
                resumed = DisruptionEnv()
                restore_disruption_json(resumed, raw)
                self.assertEqual(resumed.snapshot(), native)
                if depth < 2:
                    source.step(1 - depth)

    def test_disruption_live_export_requires_an_initialized_native_source(self):
        source = DisruptionEnv()
        with self.assertRaises(ValueError):
            export_disruption_json(source)
        source.reset(DisruptionTask(ROUTE_PAYOFFS, 2))
        with self.assertRaises(ValueError):
            export_disruption_json(source.snapshot())
