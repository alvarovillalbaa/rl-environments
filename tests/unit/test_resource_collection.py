"""T2 authored configurations for the resource-collection native contract."""

from dataclasses import replace
import unittest

from rl_environments.resource_collection import Board, ResourceCollectionEnv


class ResourceCollectionTests(unittest.TestCase):
    def setUp(self):
        self.board = Board(3, 2, 5, ((1, 1),), ((1, 0, 0), (2, 0, 1)))
        self.env = ResourceCollectionEnv(self.board)
        self.env.reset(seed=7, start=(0, 0))

    def test_items_are_feature_increments_and_collect_once(self):
        red = self.env.step(0)
        blue = self.env.step(0)
        red_again = self.env.step(1)
        self.assertEqual((red.features, blue.features, red_again.features), ((1, 0), (0, 1), (0, 0)))
        self.assertEqual(red_again.observation.collected, 3)
        self.assertEqual(red_again.observation.remaining, 2)

    def test_collision_consumes_clock_and_last_item_can_terminate(self):
        limited = ResourceCollectionEnv(replace(self.board, horizon=3))
        limited.reset(seed=0, start=(0, 0))
        self.assertEqual(limited.step(1).observation.position, (0, 0))
        limited.step(0)
        final = limited.step(0)
        self.assertEqual(final.features, (0, 1))
        self.assertTrue(final.terminated)
        self.assertFalse(final.truncated)
        self.assertEqual(limited.action_mask(), (False,) * 5)
        with self.assertRaises(RuntimeError):
            limited.step(4)

    def test_wall_blocks_and_other_board_rejects_restore(self):
        self.env.reset(seed=7, start=(0, 1))
        self.assertEqual(self.env.step(0).observation.position, (0, 1))
        other = ResourceCollectionEnv(replace(self.board, walls=()))
        with self.assertRaisesRegex(ValueError, "board mismatch"):
            other.restore(self.env.snapshot())

    def test_restore_is_atomic_and_replays_same_suffix(self):
        self.env.step(0)
        checkpoint = self.env.snapshot()
        expected = self.env.step(0)
        with self.assertRaisesRegex(ValueError, "native replay"):
            self.env.restore(replace(checkpoint, observation=replace(checkpoint.observation, collected=0)))
        self.assertEqual(self.env.snapshot().observation, expected.observation)
        replay = ResourceCollectionEnv(self.board)
        replay.restore(checkpoint)
        self.assertEqual(replay.step(0), expected)

    def test_invalid_actions_and_resets_preserve_live_state(self):
        before = self.env.snapshot()
        for action in (True, -1, 5, 2.0):
            with self.assertRaises(ValueError):
                self.env.step(action)
        with self.assertRaises(ValueError):
            self.env.reset(seed=7, start=(1, 0))
        self.assertEqual(self.env.snapshot(), before)
        self.assertEqual(self.env.reset(seed=8, start=(2, 1)).collected, 0)

    def test_board_rejects_ambiguous_or_noninteger_configuration(self):
        with self.assertRaises(ValueError):
            replace(self.board, walls=((1, 0),))
        with self.assertRaises(ValueError):
            replace(self.board, items=((1, 0, False),))
        with self.assertRaises(ValueError):
            replace(self.board, width=3.0)
