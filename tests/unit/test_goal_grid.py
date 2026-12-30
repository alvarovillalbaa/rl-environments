"""T1 hand fixtures and T2 deterministic authored episode generators."""
from dataclasses import asdict, replace
import json
import unittest

from rl_environments.goal_grid import (
    GoalGridEnv, episode_from_dict, relabel_episode, relabel_from_dict,
    validate_episode, validate_relabel,
)


def failed():
    env = GoalGridEnv(goal=(0, 2), horizon=4)
    env.reset(seed=17)
    for action in (0, 1, 0, 4):
        env.step(action)
    return env.episode()


class GoalGridTests(unittest.TestCase):
    def test_reset_mask_visibility_and_isolation(self):
        a, b = GoalGridEnv(), GoalGridEnv()
        self.assertEqual(a.action_mask(), (False,) * 5)
        with self.assertRaises(RuntimeError):
            a.step(0)
        observation = a.reset(seed=1)
        self.assertEqual(tuple(asdict(observation)), ("position", "goal", "remaining"))
        self.assertEqual(observation.position, (0, 0))
        b.reset(seed=1)
        a.step(2)
        self.assertEqual(b.snapshot().actions, ())
        self.assertEqual(a.reset(seed=1), observation)

    def test_hand_dynamics(self):
        env = GoalGridEnv(goal=(2, 1), horizon=5)
        env.reset(seed=2)
        self.assertEqual(env.step(0).observation.position, (1, 0))
        self.assertEqual(env.step(1).observation.position, (0, 0))
        self.assertEqual(env.step(3).observation.position, (0, -1))
        self.assertEqual(env.step(4).observation.position, (0, -1))
        result = env.step(2)
        self.assertEqual((result.reward, result.terminated, result.truncated), (0.0, False, True))

    def test_goal_priority_last_step_and_after_end(self):
        env = GoalGridEnv(goal=(1, 0), horizon=1)
        env.reset(seed=0)
        result = env.step(0)
        self.assertEqual((result.reward, result.terminated, result.truncated), (1.0, True, False))
        self.assertEqual(env.action_mask(), (False,) * 5)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_invalid_inputs_preserve_state(self):
        env = GoalGridEnv()
        env.reset(seed=0)
        before = env.snapshot()
        for value in (True, 0.0, -1, 5, "0", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                env.step(value)
            self.assertEqual(env.snapshot(), before)
        for kwargs in ({"horizon": True}, {"goal": (True, 0)}, {"goal": (0, 0)}, {"start": [0, 0]}, {"horizon": 33}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GoalGridEnv(**kwargs)
        for seed in (True, -1, 1.0, 2**63):
            with self.assertRaises(ValueError):
                env.reset(seed=seed)
            self.assertEqual(env.snapshot(), before)

    def test_snapshot_branch_and_atomic_rejection(self):
        env = GoalGridEnv(goal=(2, 0))
        env.reset(seed=5)
        env.step(0)
        root = env.snapshot()
        expected = env.step(0)
        env.restore(root)
        self.assertEqual(env.step(0), expected)
        before = env.snapshot()
        for bad in (replace(root, states=((0, 0), (9, 9))), replace(root, seed=True),
                    replace(root, terminated=0), replace(root, horizon=9), replace(root, actions=(False,))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                env.restore(bad)
            self.assertEqual(env.snapshot(), before)

    def test_complete_record_replay_and_json(self):
        source = failed()
        self.assertTrue(source.truncated)
        self.assertEqual(episode_from_dict(json.loads(json.dumps(asdict(source)))), source)
        self.assertEqual(validate_episode(source), source)
        for bad in (replace(source, states=source.states[:-1]), replace(source, terminated=True),
                    replace(source, states=((1, 0),) + source.states[1:]), replace(source, version="other")):
            with self.assertRaises(ValueError):
                validate_episode(bad)

    def test_hindsight_uses_first_hit_and_recomputes_end(self):
        source = failed()
        result = relabel_episode(source, goal=(1, 0), witness_step=3)
        self.assertEqual((result.first_hit_step, result.witness_step), (1, 3))
        self.assertEqual(result.episode.actions, (0,))
        self.assertEqual((result.episode.terminated, result.episode.truncated), (True, False))
        self.assertEqual(validate_relabel(source, result), result)
        self.assertEqual(relabel_from_dict(source, json.loads(json.dumps(asdict(result)))), result)

    def test_hindsight_rejects_forgery_and_entire_bad_source(self):
        source = failed()
        result = relabel_episode(source, goal=(1, 0), witness_step=3)
        for bad in (replace(result, source_sha256="0" * 64), replace(result, first_hit_step=True),
                    replace(result, witness_step=True), replace(result, relabeled_sha256="0" * 64),
                    replace(result, episode=replace(result.episode, seed=19))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_relabel(source, bad)
        corrupted = replace(source, states=source.states[:-1] + ((9, 9),))
        with self.assertRaises(ValueError):
            relabel_episode(corrupted, goal=(1, 0), witness_step=1)
        for goal, step in (((0, 0), 2), ((2, 0), 3), ((1, 0), 0)):
            with self.assertRaises(ValueError):
                relabel_episode(source, goal=goal, witness_step=step)

    def test_post_terminal_suffix_is_rejected(self):
        env = GoalGridEnv(horizon=2)
        env.reset(seed=0)
        env.step(0)
        source = env.episode()
        with self.assertRaises(ValueError):
            validate_episode(replace(source, actions=(0, 4), states=((0, 0), (1, 0), (1, 0))))

    def test_translation_and_seed_invariance(self):
        for seed in range(8):
            a = GoalGridEnv(goal=(2, 1), horizon=3)
            b = GoalGridEnv(start=(3, -2), goal=(5, -1), horizon=3)
            a.reset(seed=seed)
            b.reset(seed=seed + 100)
            for action in (0, 2, 0):
                x, y = a.step(action), b.step(action)
                self.assertEqual(x.reward, y.reward)
                self.assertEqual(y.observation.position, (x.observation.position[0] + 3, x.observation.position[1] - 2))
            self.assertTrue(a.episode().terminated)


if __name__ == "__main__":
    unittest.main()
