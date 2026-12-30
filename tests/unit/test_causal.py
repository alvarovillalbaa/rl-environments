"""T2 authored causal mechanisms; exact hand expectations, no external resources."""

from dataclasses import FrozenInstanceError, fields, replace
from fractions import Fraction as F
import random
import unittest

from rl_environments.causal import (
    CausalDiscoveryEnv, CausalObservation, CopyModel, Forecast, Probe,
    enumerate_copy_models,
)


class CausalTests(unittest.TestCase):
    def test_observation_cannot_distinguish_chain_and_common_cause(self):
        chain, common = CopyModel((None, 0, 1)), CopyModel((None, None, None))
        for u in (0, 1):
            self.assertEqual(chain.evaluate(u), (u, u, u))
            self.assertEqual(common.evaluate(u), (u, u, u))
        self.assertEqual(chain.evaluate(1, Probe(0, 0)), (0, 0, 0))
        self.assertEqual(common.evaluate(1, Probe(0, 0)), (0, 1, 1))

    def test_do_replaces_only_selected_equation_and_recomputes_descendants(self):
        model = CopyModel((None, 0, 1, None))
        self.assertEqual(model.evaluate(1, Probe(1, 0)), (1, 0, 0, 1))
        self.assertEqual(model.marginals(Probe(1, 0)), (F(1, 2), F(0), F(0), F(1, 2)))
        reverse = CopyModel((2, 0, None))
        self.assertEqual(reverse.evaluate(1, Probe(0, 0)), (0, 0, 1))

    def test_complete_finite_families_and_distinct_parent_assignments(self):
        for n, expected in ((2, 3), (3, 16), (4, 125)):
            models = enumerate_copy_models(n)
            self.assertEqual(len(models), expected)
            self.assertEqual(len({m.parents for m in models}), expected)
            self.assertIn(CopyModel((None,)*n), models)
        for n in (True, 1, 5, 3.0):
            with self.assertRaises(ValueError): enumerate_copy_models(n)

    def test_invalid_models_and_probes_reject(self):
        for parents in ([None, 0], (0, None), (1, 0), (None, 5), (None, True), (None, 0.0), (None,)):
            with self.subTest(parents=parents), self.assertRaises(ValueError): CopyModel(parents)
        for args in ((None, 0), (True, 0), (0, True), (-1, 0), (0, 2), (0, None)):
            with self.assertRaises(ValueError): Probe(*args)
        with self.assertRaises(ValueError): CopyModel((None, 0)).evaluate(True)
        with self.assertRaises(ValueError): CopyModel((None, 0)).evaluate(0, Probe(2, 0))

    def test_public_observation_has_no_mechanism_or_rng_identity(self):
        self.assertEqual({f.name for f in fields(CausalObservation)},
                         {'sample', 'last_probe', 'experiments', 'remaining', 'transition'})
        a = CausalDiscoveryEnv(CopyModel((None, 0, 1)))
        b = CausalDiscoveryEnv(CopyModel((None, None, None)))
        self.assertEqual(a.reset(7), b.reset(7))
        for _ in range(4): self.assertEqual(a.step(Probe()), b.step(Probe()))
        with self.assertRaises(FrozenInstanceError): a._observation().sample = (0, 0, 0)

    def test_one_fresh_seeded_draw_per_probe_and_instance_isolation(self):
        env = CausalDiscoveryEnv(CopyModel((None, None, None)))
        other = CausalDiscoveryEnv(CopyModel((None, None, None)))
        rng = random.Random(17); env.reset(17); other.reset(17); saved = other.snapshot()
        for _ in range(4): self.assertEqual(env.step(Probe()).observation.sample, (rng.randrange(2),)*3)
        self.assertEqual(other.snapshot(), saved)
        start = env.reset(17)
        self.assertEqual(start, CausalObservation(None, None, 0, 4, 0))

    def test_masks_budget_exhaustion_and_terminal_forecast(self):
        env = CausalDiscoveryEnv(CopyModel((None, 0, 1)), experiment_budget=1)
        self.assertEqual(env.action_mask(), (False,)*8)
        env.reset(7)
        self.assertEqual(env.action_mask(), (True, True, True, True, True, False, False, True))
        sampled = env.step(Probe(0, 0))
        self.assertEqual(sampled.reward, F(-1, 100))
        self.assertFalse(sampled.terminated or sampled.truncated)
        self.assertEqual(env.action_mask(), (False,)*7+(True,))
        final = env.step(Forecast(((F(1, 2),)*3,)*2))
        self.assertEqual(final.reward, F(0))
        self.assertTrue(final.terminated); self.assertFalse(final.truncated)
        self.assertEqual(env.action_mask(), (False,)*8)
        with self.assertRaises(RuntimeError): env.step(Probe())

    def test_exact_terminal_marginal_error_excludes_forced_variable(self):
        env = CausalDiscoveryEnv(CopyModel((2, 2, None)), experiment_budget=0)
        env.reset(7)
        final = env.step(Forecast(((F(1, 2),)*3,)*2))
        self.assertEqual(final.reward, F(-1, 4))
        env.reset(7)
        # Deliberately wrong forced-node predictions do not affect the score.
        perfect = env.step(Forecast(((F(0), F(0), F(1)), (F(1), F(1), F(0)))))
        self.assertEqual(perfect.reward, F(0))

    def test_truncation_and_forecast_terminal_priority(self):
        env = CausalDiscoveryEnv(CopyModel((None, 0, 1)), time_limit=1)
        env.reset(0); last = env.step(Probe())
        self.assertEqual((last.terminated, last.truncated), (False, True))
        env.reset(0); last = env.step(Forecast(((F(1, 2),)*3,)*2))
        self.assertEqual((last.terminated, last.truncated), (True, False))

    def test_invalid_actions_and_forecasts_preserve_state(self):
        env = CausalDiscoveryEnv(CopyModel((None, 0, 1)), experiment_budget=0)
        with self.assertRaises(RuntimeError): env.snapshot()
        with self.assertRaises(RuntimeError): env.step(Probe())
        env.reset(7); saved = env.snapshot()
        for action in (True, {}, Probe(), Probe(2, 1), Forecast(((F(0), F(1)),))):
            with self.assertRaises(ValueError): env.step(action)
            self.assertEqual(env.snapshot(), saved)
        for probabilities in (([F(0), F(1)],), ((0.0, F(1)),), ((F(-1), F(1)),), ()):
            with self.assertRaises(ValueError): Forecast(probabilities)

    def test_configuration_is_typed_and_targets_cannot_be_explored(self):
        model = CopyModel((None, 0, 1))
        for kwargs in ({'experiment_budget':True}, {'query_nodes':(0, 0)}, {'query_nodes':(True,)},
                       {'query_nodes':(2,)}, {'targets':(Probe(),)}, {'query_cost':0.01}, {'time_limit':0}):
            with self.assertRaises(ValueError): CausalDiscoveryEnv(model, **kwargs)
        with self.assertRaises(ValueError): CausalDiscoveryEnv(model).reset(True)

    def test_snapshot_replays_rng_and_can_restore_into_another_instance(self):
        model = CopyModel((None, 0, 1)); env = CausalDiscoveryEnv(model)
        env.reset(17); env.step(Probe()); saved = env.snapshot()
        expected = (env.step(Probe(0, 0)), env.step(Probe()))
        other = CausalDiscoveryEnv(model); restored = other.restore(saved)
        self.assertEqual(restored.transition, 1)
        self.assertEqual((other.step(Probe(0, 0)), other.step(Probe())), expected)
        env.restore(saved)
        self.assertEqual((env.step(Probe(0, 0)), env.step(Probe())), expected)

    def test_forged_or_inconsistent_snapshots_reject_atomically(self):
        env = CausalDiscoveryEnv(CopyModel((None, 0, 1))); env.reset(7); saved = env.snapshot()
        bad = [replace(saved, version='unknown'), replace(saved, experiment_budget=True),
               replace(saved, seed=True), replace(saved, actions=[Probe()]),
               replace(saved, actions=(Probe(2, 0),)), replace(saved, rng_state=()),
               replace(saved, actions=(Probe(),)*6), replace(saved, model=CopyModel((None, None, None)))]
        for snapshot in bad:
            with self.assertRaises(ValueError): env.restore(snapshot)
            self.assertEqual(env.snapshot(), saved)

    def test_ended_snapshot_preserves_termination_without_consuming_rng(self):
        env = CausalDiscoveryEnv(CopyModel((None, 0, 1)))
        env.reset(7); env.step(Probe()); before = env.snapshot().rng_state
        env.step(Forecast(((F(1,2),)*3,)*2)); saved = env.snapshot()
        self.assertEqual(saved.rng_state, before)
        env.reset(19); observation = env.restore(saved)
        self.assertEqual(observation.transition, 2)
        self.assertEqual(env.action_mask(), (False,)*8)
        with self.assertRaises(RuntimeError): env.step(Probe())


if __name__ == '__main__': unittest.main()
