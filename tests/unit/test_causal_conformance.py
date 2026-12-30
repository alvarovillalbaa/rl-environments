"""T2 bounded local fault controls; no shared/production target or external effects."""

from dataclasses import replace
from fractions import Fraction
import random
import unittest

from rl_environments.causal import CausalDiscoveryEnv, CopyModel, Probe
from rl_environments.causal_conformance import run_causal_conformance


class CausalConformanceTests(unittest.TestCase):
    def test_declared_native_contract_on_distinct_hidden_mechanisms(self):
        for model in (CopyModel((None, None, None)), CopyModel((None, 0, 1)),
                      CopyModel((2, 2, None)), CopyModel((2, 0, None))):
            report = run_causal_conformance(lambda: CausalDiscoveryEnv(model), model)
            self.assertTrue(report.passed, report.to_dict())
            self.assertEqual(len(report.checks), 7)

    def test_conditioning_instead_of_do_is_detected(self):
        class Conditioning(CausalDiscoveryEnv):
            def _draw(self, probe):
                if probe.node is None: return super()._draw(probe)
                self._rng.randrange(2)
                return (probe.value,)*self.node_count
        model = CopyModel((None, None, None))
        report = run_causal_conformance(lambda: Conditioning(model), model)
        self.assertFalse(report.passed)
        self.assertFalse(next(c for c in report.checks if c.name=='structural_and_seeded').passed)

    def test_omitted_rng_restoration_is_detected(self):
        class MissingRNG(CausalDiscoveryEnv):
            def restore(self, snapshot):
                result = super().restore(snapshot)
                self._rng = random.Random(snapshot.seed+1)
                return result
        model = CopyModel((None, None, None))
        report = run_causal_conformance(lambda: MissingRNG(model), model)
        self.assertFalse(next(c for c in report.checks if c.name=='snapshot_replay').passed)

    def test_wrong_terminal_reward_is_detected(self):
        class WrongReward(CausalDiscoveryEnv):
            def step(self, action):
                result = super().step(action)
                return replace(result, reward=Fraction(0)) if result.terminated else result
        model = CopyModel((2, 2, None))
        report = run_causal_conformance(lambda: WrongReward(model), model)
        self.assertFalse(next(c for c in report.checks if c.name=='terminal_grading').passed)

    def test_endless_episode_is_detected(self):
        class ExtraBudget(CausalDiscoveryEnv):
            def step(self, action):
                if type(action) is Probe and self._experiments==self._budget:
                    self._experiments -= 1
                return super().step(action)
        model = CopyModel((None, 0, 1))
        report = run_causal_conformance(lambda: ExtraBudget(model), model)
        self.assertFalse(next(c for c in report.checks if c.name=='budget_masks').passed)

    def test_checker_rejects_unbounded_or_empty_seed_inputs(self):
        model = CopyModel((None, 0, 1))
        with self.assertRaises(ValueError): run_causal_conformance(lambda: CausalDiscoveryEnv(model), model, seeds=())
        report = run_causal_conformance(lambda: CausalDiscoveryEnv(model, experiment_budget=0), model)
        self.assertFalse(report.passed)


if __name__ == '__main__': unittest.main()
