"""Bounded conformance for causal-discovery/v1, with independent graph traversal."""

from dataclasses import fields, replace
from fractions import Fraction
import random

from .causal import CausalDiscoveryEnv, CausalObservation, CausalResult, CopyModel, Forecast, Probe
from .conformance import CheckResult, ConformanceReport


def _reference(model, bit, probe):
    """Set descendants by ancestor membership instead of executing equations."""
    result = []
    for node in range(model.node_count):
        ancestor = node
        while ancestor is not None and ancestor != probe.node:
            ancestor = model.parents[ancestor]
        result.append(probe.value if probe.node is not None and ancestor == probe.node else bit)
    return tuple(result)


def run_causal_conformance(factory, expected_model: CopyModel, seeds=(0, 1, 17)):
    """Factory needs budget >=2 and no external truncation; probes stay bounded.

    The caller supplies the privileged expected mechanism. A policy must not
    receive that mechanism, this checker, model methods or snapshots.
    """
    if type(expected_model) is not CopyModel or not seeds or len(seeds) > 16 or any(type(s) is not int for s in seeds):
        raise ValueError("expected model and 1 through 16 integer seeds required")
    checks = []

    def require(condition, message):
        if not condition: raise AssertionError(message)

    def check(name, probe):
        try: probe()
        except Exception as exc: checks.append(CheckResult(name, False, f"{type(exc).__name__}: {exc}"))
        else: checks.append(CheckResult(name, True, "passed bounded causal probes"))

    def configured():
        env = factory()
        require(isinstance(env, CausalDiscoveryEnv), "native causal environment required")
        require(env.node_count == expected_model.node_count, "model size mismatch")
        require(2 <= env.experiment_budget <= 64 and env.time_limit is None,
                "checker requires 2..64 experiments without external truncation")
        require(bool(env.query_nodes), "at least one intervention node required")
        return env

    def trace(seed):
        env = configured(); first = env.reset(seed); rng = random.Random(seed)
        for step in range(env.experiment_budget):
            action = Probe() if step % 3 == 0 else Probe(env.query_nodes[(step-1) % len(env.query_nodes)], step % 2)
            actual = env.step(action)
            expected = _reference(expected_model, rng.randrange(2), action)
            require(type(actual) is CausalResult and type(actual.observation) is CausalObservation, "native return types differ")
            require(actual.observation == CausalObservation(expected, action, step+1, env.experiment_budget-step-1, step+1),
                    "probe differs from independent structural/RNG expectation")
            require(actual.reward == -env.query_cost and not actual.terminated and not actual.truncated,
                    "experiment cost or lifecycle differs")
        return first, env.snapshot()

    def structural_and_seeded():
        for seed in seeds: require(trace(seed) == trace(seed), "seeded execution differs")
        for node in range(expected_model.node_count):
            for value in (0, 1):
                action = Probe(node, value)
                for bit in (0, 1):
                    require(expected_model.evaluate(bit, action) == _reference(expected_model, bit, action),
                            "model equations disagree with independent descendants")

    def visibility_and_ambiguity():
        require(tuple(f.name for f in fields(CausalObservation)) ==
                ("sample", "last_probe", "experiments", "remaining", "transition"), "hidden observation field")
        for seed in seeds:
            env = configured(); initial = env.reset(seed)
            require(initial == CausalObservation(None, None, 0, env.experiment_budget, 0), "reset reveals hidden state")
            rng = random.Random(seed)
            for _ in range(env.experiment_budget):
                result = env.step(Probe())
                require(result.observation.sample == (rng.randrange(2),)*env.node_count,
                        "ordinary observations differ from shared-root process")

    def instance_isolation():
        left, right = configured(), configured(); left.reset(seeds[0]); right.reset(seeds[-1])
        saved = right.snapshot(); left.step(Probe()); left.reset(seeds[-1]+1)
        require(right.snapshot() == saved, "another instance changed this episode")

    def restoration():
        for seed in seeds:
            env = configured(); env.reset(seed); env.step(Probe()); root = env.snapshot()
            action = Probe(env.query_nodes[0], 0); expected = env.step(action)
            env.restore(root); require(env.step(action) == expected, "snapshot RNG replay differs")
            other = configured(); other.restore(root)
            require(other.step(action) == expected, "fresh instance restoration differs")

    def rejection():
        env = configured(); require(not any(env.action_mask()), "uninitialized actions enabled")
        try: env.step(Probe())
        except RuntimeError: pass
        else: raise AssertionError("step before reset accepted")
        env.reset(seeds[0]); saved = env.snapshot()
        for action in (True, None, {}, env.targets[0], Forecast(((Fraction(0), Fraction(1)),))):
            try: env.step(action)
            except ValueError: pass
            else: raise AssertionError("invalid/masked action accepted")
            require(env.snapshot() == saved, "invalid action changed state")
        for snapshot in (replace(saved, version="unknown"), replace(saved, rng_state=()),
                         replace(saved, seed=True), replace(saved, actions=(env.targets[0],))):
            try: env.restore(snapshot)
            except ValueError: pass
            else: raise AssertionError("inconsistent snapshot accepted")
            require(env.snapshot() == saved, "invalid restore changed state")

    def grading():
        env = configured()
        truth = []
        for target in env.targets:
            zero, one = _reference(expected_model, 0, target), _reference(expected_model, 1, target)
            truth.append(tuple(Fraction(a+b, 2) for a, b in zip(zero, one)))
        env.reset(seeds[0]); final = env.step(Forecast(tuple(truth)))
        require(final.reward == 0 and final.terminated and not final.truncated, "perfect forecast scored incorrectly")
        env.reset(seeds[0]); forecast = tuple((Fraction(0),)*env.node_count for _ in env.targets)
        loss = sum((truth[t][node]**2 for t, target in enumerate(env.targets)
                    for node in range(env.node_count) if node != target.node), Fraction())
        count = len(env.targets)*(env.node_count-1)
        result = env.step(Forecast(forecast))
        require(result.reward == -loss/count, "terminal error differs from hand scoring")
        require(not any(env.action_mask()), "ended episode exposes actions")
        try: env.step(Probe())
        except RuntimeError: pass
        else: raise AssertionError("ended episode accepts action")

    def budget_masks():
        env = configured(); env.reset(seeds[0])
        for _ in range(env.experiment_budget):
            mask = env.action_mask()
            require(mask[0] and mask[-1], "observe or forecast masked during active budget")
            require(all(mask[1+2*n+b] == (n in env.query_nodes)
                        for n in range(env.node_count) for b in (0, 1)), "held-out intervention mask differs")
            env.step(Probe())
        require(env.action_mask() == (False,)*(2*env.node_count+1)+(True,), "forecast not available at budget end")
        saved = env.snapshot()
        try: env.step(Probe())
        except ValueError: pass
        else: raise AssertionError("exhausted budget accepts experiment")
        require(env.snapshot() == saved, "exhausted-budget action mutated episode")

    for name, probe in (("structural_and_seeded", structural_and_seeded),
                        ("visibility_and_ambiguity", visibility_and_ambiguity),
                        ("instance_isolation", instance_isolation), ("snapshot_replay", restoration),
                        ("atomic_rejection", rejection), ("terminal_grading", grading),
                        ("budget_masks", budget_masks)):
        check(name, probe)
    return ConformanceReport("causal-discovery/v1", tuple(seeds), tuple(checks))
