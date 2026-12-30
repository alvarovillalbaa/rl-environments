"""Binary copy mechanisms and a native experiment/forecast environment.

Roots share one unobserved fair bit per probe. Interventions replace one
equation; this deliberately distinguishes interventions from conditioning.
The simulator/model/snapshot APIs are privileged, never policy observations.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import random


def _integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


@dataclass(frozen=True)
class Probe:
    """``Probe()`` observes; ``Probe(node, bit)`` performs a hard intervention."""

    node: int | None = None
    value: int | None = None

    def __post_init__(self):
        if self.node is None:
            if self.value is not None:
                raise ValueError("natural observation has no forced value")
        else:
            _integer(self.node, "probe node", 0, 5)
            _integer(self.value, "probe value", 0, 1)


@dataclass(frozen=True)
class CopyModel:
    """Acyclic single-parent equations; all root equations copy the same U."""

    parents: tuple[int | None, ...]

    def __post_init__(self):
        if type(self.parents) is not tuple or not 2 <= len(self.parents) <= 6:
            raise ValueError("parents must be a tuple of length 2 through 6")
        for node, parent in enumerate(self.parents):
            if parent is not None:
                _integer(parent, "parent", 0, len(self.parents)-1)
            seen = {node}
            while parent is not None:
                if parent in seen:
                    raise ValueError("parent graph contains a cycle")
                seen.add(parent)
                parent = self.parents[parent]
                if parent is not None:
                    _integer(parent, "parent", 0, len(self.parents)-1)

    @property
    def node_count(self):
        return len(self.parents)

    def evaluate(self, exogenous: int, probe: Probe = Probe()) -> tuple[int, ...]:
        """Privileged structural equation execution for an explicit U."""
        _integer(exogenous, "exogenous bit", 0, 1)
        if type(probe) is not Probe or (probe.node is not None and probe.node >= self.node_count):
            raise ValueError("probe must belong to this model")
        values = {}

        def value(node):
            if node not in values:
                parent = self.parents[node]
                values[node] = (probe.value if node == probe.node else
                                exogenous if parent is None else value(parent))
            return values[node]

        return tuple(value(node) for node in range(self.node_count))

    def marginals(self, probe: Probe = Probe()) -> tuple[Fraction, ...]:
        """Exact P(V_i=1 | do(probe)), or natural marginals, over both U values."""
        zero, one = self.evaluate(0, probe), self.evaluate(1, probe)
        return tuple(Fraction(a+b, 2) for a, b in zip(zero, one))


def enumerate_copy_models(node_count: int) -> tuple[CopyModel, ...]:
    """Enumerate the complete bounded family, including shared-root confounding."""
    _integer(node_count, "enumerated node count", 2, 4)
    result = []
    for parents in product((None, *range(node_count)), repeat=node_count):
        try:
            model = CopyModel(parents)
        except ValueError:
            continue
        result.append(model)
    return tuple(result)


@dataclass(frozen=True)
class Forecast:
    """One tuple of exact marginal probabilities for each public target probe."""

    probabilities: tuple[tuple[Fraction, ...], ...]

    def __post_init__(self):
        if type(self.probabilities) is not tuple or not 1 <= len(self.probabilities) <= 12:
            raise ValueError("forecast requires 1 through 12 target tuples")
        for row in self.probabilities:
            if type(row) is not tuple or not 2 <= len(row) <= 6:
                raise ValueError("forecast row requires 2 through 6 probabilities")
            if any(type(p) is not Fraction or not 0 <= p <= 1 for p in row):
                raise ValueError("probabilities must be Fractions in [0, 1]")


@dataclass(frozen=True)
class CausalObservation:
    sample: tuple[int, ...] | None
    last_probe: Probe | None
    experiments: int
    remaining: int
    transition: int


@dataclass(frozen=True)
class CausalResult:
    observation: CausalObservation
    reward: Fraction
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class CausalSnapshot:
    version: str
    model: CopyModel
    experiment_budget: int
    query_nodes: tuple[int, ...]
    targets: tuple[Probe, ...]
    query_cost: Fraction
    time_limit: int | None
    seed: int
    actions: tuple[Probe | Forecast, ...]
    rng_state: tuple


class CausalDiscoveryEnv:
    """Probe a hidden copy mechanism, then forecast held-out effects.

    A probe consumes one budget unit, one fresh exogenous bit and ``query_cost``.
    Exhausting experiment budget leaves forecasting enabled. A forecast earns
    negative exact marginal MSE and terminates. The forcibly set target node is
    excluded from grading. External time limits truncate probes; a forecast
    on the final transition instead terminates normally. No oracle is exposed
    through observations or intermediate rewards.
    """

    version = "causal-discovery/v1"

    def __init__(self, model: CopyModel, experiment_budget: int = 4,
                 query_nodes: tuple[int, ...] | None = None,
                 targets: tuple[Probe, ...] | None = None,
                 query_cost: Fraction = Fraction(1, 100), time_limit: int | None = None):
        if type(model) is not CopyModel:
            raise ValueError("model must be a CopyModel")
        _integer(experiment_budget, "experiment budget", 0, 64)
        if query_nodes is None:
            query_nodes = tuple(range(model.node_count-1))
        if targets is None:
            targets = (Probe(model.node_count-1, 0), Probe(model.node_count-1, 1))
        if type(query_nodes) is not tuple:
            raise ValueError("query nodes must be a unique tuple")
        for node in query_nodes:
            _integer(node, "query node", 0, model.node_count-1)
        if len(query_nodes) != len(set(query_nodes)):
            raise ValueError("query nodes must be unique")
        if type(targets) is not tuple or not 1 <= len(targets) <= 12:
            raise ValueError("targets must be a nonempty unique tuple")
        for target in targets:
            if (type(target) is not Probe or target.node is None or target.node >= model.node_count
                    or target.node in query_nodes):
                raise ValueError("target interventions must be held out from query nodes")
        if len(set(targets)) != len(targets):
            raise ValueError("targets must be unique")
        if type(query_cost) is not Fraction or query_cost < 0 or query_cost > 1:
            raise ValueError("query cost must be a Fraction in [0, 1]")
        if time_limit is not None:
            _integer(time_limit, "time limit", 1, 65)
        self._model = model
        self._budget = experiment_budget
        self._query_nodes = query_nodes
        self._targets = targets
        self._cost = query_cost
        self._limit = time_limit
        self._initialized = False

    @property
    def node_count(self): return self._model.node_count

    @property
    def experiment_budget(self): return self._budget

    @property
    def query_nodes(self): return self._query_nodes

    @property
    def targets(self): return self._targets

    @property
    def query_cost(self): return self._cost

    @property
    def time_limit(self): return self._limit

    def reset(self, seed: int) -> CausalObservation:
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self._seed = seed
        self._rng = random.Random(seed)
        self._actions = ()
        self._experiments = 0
        self._sample = self._last_probe = None
        self._ended = False
        self._initialized = True
        return self._observation()

    def _observation(self):
        return CausalObservation(self._sample, self._last_probe, self._experiments,
                                 self._budget-self._experiments, len(self._actions))

    def action_mask(self) -> tuple[bool, ...]:
        """Observe, do(0,0), do(0,1), ..., do(n-1,1), forecast."""
        active = self._initialized and not self._ended
        query = active and self._experiments < self._budget
        return (query, *(query and node in self._query_nodes
                         for node in range(self.node_count) for _ in range(2)), active)

    def _draw(self, probe):
        return self._model.evaluate(self._rng.randrange(2), probe)

    def step(self, action: Probe | Forecast) -> CausalResult:
        if type(action) not in (Probe, Forecast):
            raise ValueError("expected a Probe or Forecast")
        if not self._initialized or self._ended:
            raise RuntimeError("reset is required before stepping a new episode")
        terminated = type(action) is Forecast
        if terminated:
            if len(action.probabilities) != len(self._targets) or any(
                    len(row) != self.node_count for row in action.probabilities):
                raise ValueError("forecast shape differs from public targets")
            errors = [(p-truth)**2 for target, row in zip(self._targets, action.probabilities)
                      for node, (p, truth) in enumerate(zip(row, self._model.marginals(target)))
                      if node != target.node]
            reward = -sum(errors, Fraction())/len(errors)
        else:
            if self._experiments == self._budget:
                raise ValueError("experiment budget exhausted; forecast remains enabled")
            if action.node is not None and action.node not in self._query_nodes:
                raise ValueError("intervention is masked or belongs to held-out targets")
            self._sample = self._draw(action)
            self._last_probe = action
            self._experiments += 1
            reward = -self._cost
        self._actions += (action,)
        truncated = not terminated and self._limit is not None and len(self._actions) >= self._limit
        self._ended = terminated or truncated
        return CausalResult(self._observation(), reward, terminated, truncated)

    def snapshot(self) -> CausalSnapshot:
        if not self._initialized:
            raise RuntimeError("reset is required before taking a snapshot")
        return CausalSnapshot(self.version, self._model, self._budget, self._query_nodes,
                              self._targets, self._cost, self._limit, self._seed,
                              self._actions, self._rng.getstate())

    def restore(self, snapshot: CausalSnapshot) -> CausalObservation:
        """Replay bounded actions to validate reachable state and RNG atomically."""
        if type(snapshot) is not CausalSnapshot:
            raise ValueError("expected a CausalSnapshot")
        actual = (snapshot.version, snapshot.model, snapshot.experiment_budget, snapshot.query_nodes,
                  snapshot.targets, snapshot.query_cost, snapshot.time_limit)
        expected = (self.version, self._model, self._budget, self._query_nodes,
                    self._targets, self._cost, self._limit)
        # Representation equality also rejects bool/float aliases of integer fields.
        if repr(actual) != repr(expected):
            raise ValueError("snapshot version/configuration mismatch")
        if type(snapshot.actions) is not tuple or len(snapshot.actions) > self._budget+1:
            raise ValueError("snapshot action history exceeds the bounded episode")
        candidate = CausalDiscoveryEnv(self._model, self._budget, self._query_nodes,
                                       self._targets, self._cost, self._limit)
        try:
            candidate.reset(snapshot.seed)
            for action in snapshot.actions:
                candidate.step(action)
        except (ValueError, RuntimeError, TypeError) as exc:
            raise ValueError("snapshot action history is invalid") from exc
        if repr(candidate._rng.getstate()) != repr(snapshot.rng_state):
            raise ValueError("snapshot RNG state disagrees with seeded action replay")
        for name in ("_seed", "_rng", "_actions", "_experiments", "_sample", "_last_probe", "_ended", "_initialized"):
            setattr(self, name, getattr(candidate, name))
        return self._observation()
