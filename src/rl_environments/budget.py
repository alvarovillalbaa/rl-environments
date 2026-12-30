"""Resource-budget service dynamics; overspending is observable and remains legal."""
from dataclasses import asdict, dataclass
import json
import math


VERSION = "resource-budget/v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum},{maximum}]")
    return value


def _array(value, name, minimum, maximum):
    if type(value) is not tuple or not 1 <= len(value) <= 8:
        raise ValueError(f"{name} must be an immutable tuple of length 1..8")
    for x in value:
        _integer(x, name, minimum, maximum)
    return value


@dataclass(frozen=True)
class BudgetConfig:
    values: tuple[int, ...]
    unit_costs: tuple[int, ...]
    refills: tuple[int, ...]
    budget: int
    time_limit: int | None = None


@dataclass(frozen=True)
class BudgetObservation:
    step: int
    remaining: int
    value: int
    unit_cost: int
    received: int
    spent: int
    balance: int


@dataclass(frozen=True)
class BudgetStep:
    observation: BudgetObservation
    reward: float
    resource_cost: int
    post_action_balance: int
    violated: bool
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class BudgetSnapshot:
    version: str
    config: BudgetConfig
    seed: int
    actions: tuple[int, ...]
    spent: int
    reward: float
    received: int
    ever_violated: bool
    max_excess: int
    prefix_excess: int
    terminated: bool
    truncated: bool


class BudgetEnv:
    """Actions 0/1/2 buy no/half/full service; all are legal during an episode."""

    version = VERSION

    def __init__(self, *, values, unit_costs, budget, refills=None, time_limit=None):
        _array(values, "values", 0, 16)
        _array(unit_costs, "unit_costs", 1, 3)
        if refills is None:
            refills = (0,) * len(values)
        _array(refills, "refills", 0, 8)
        if len(values) != len(unit_costs) or len(values) != len(refills) or refills[0] != 0:
            raise ValueError("configuration lengths must agree and initial refill must be zero")
        _integer(budget, "budget", 0, 16)
        if time_limit is not None:
            _integer(time_limit, "time_limit", 1, len(values))
        self._config = BudgetConfig(values, unit_costs, refills, budget, time_limit)
        self._record = None

    @property
    def config(self):
        return self._config

    @property
    def horizon(self):
        return len(self._config.values)

    def _observation(self):
        r = self._record
        step = len(r.actions)
        ended = r.terminated or r.truncated
        return BudgetObservation(step, self.horizon - step,
            0 if ended else self.config.values[step], 0 if ended else self.config.unit_costs[step],
            r.received, r.spent, r.received - r.spent)

    def reset(self, *, seed):
        _integer(seed, "seed", 0, 2**63 - 1)
        self._record = BudgetSnapshot(VERSION, self.config, seed, (), 0, 0.0, self.config.budget,
                                      False, 0, 0, False, False)
        return self._observation()

    def action_mask(self):
        active = self._record is not None and not (self._record.terminated or self._record.truncated)
        return (active,) * 3

    def step(self, action):
        _integer(action, "action", 0, 2)
        if not self.action_mask()[action]:
            raise RuntimeError("reset required before stepping a new episode")
        r = self._record
        index = len(r.actions)
        resource_cost = action * self.config.unit_costs[index]
        reward = action * self.config.values[index] / 2
        spent = r.spent + resource_cost
        post_balance = r.received - spent
        violated = post_balance < 0
        excess = max(0, -post_balance)
        actions = r.actions + (action,)
        clock = len(actions)
        terminated = clock == self.horizon
        truncated = not terminated and clock == self.config.time_limit
        received = r.received
        if not (terminated or truncated):
            received += self.config.refills[clock]
        self._record = BudgetSnapshot(VERSION, self.config, r.seed, actions, spent, r.reward + reward,
            received, r.ever_violated or violated, max(r.max_excess, excess),
            r.prefix_excess + excess, terminated, truncated)
        return BudgetStep(self._observation(), reward, resource_cost, post_balance, violated, terminated, truncated)

    def snapshot(self):
        if self._record is None:
            raise RuntimeError("reset required before snapshot")
        return self._record

    def episode(self):
        r = self.snapshot()
        if not (r.terminated or r.truncated):
            raise RuntimeError("complete episode required")
        return r

    def restore(self, record):
        checked = validate_snapshot(record)
        if checked.config != self.config:
            raise ValueError("snapshot configuration differs")
        self._record = checked
        return self._observation()


def validate_snapshot(record, *, complete=False):
    if type(record) is not BudgetSnapshot or type(record.version) is not str or record.version != VERSION:
        raise ValueError("snapshot schema/version differs")
    if type(record.config) is not BudgetConfig or type(record.actions) is not tuple:
        raise ValueError("immutable native configuration/actions required")
    for name in ("spent", "received", "max_excess", "prefix_excess"):
        if type(getattr(record, name)) is not int:
            raise ValueError("integer accumulator required")
    if type(record.reward) is not float or not math.isfinite(record.reward):
        raise ValueError("finite float reward required")
    for name in ("ever_violated", "terminated", "truncated"):
        if type(getattr(record, name)) is not bool:
            raise ValueError("strict boolean flag required")
    env = BudgetEnv(**asdict(record.config))
    env.reset(seed=record.seed)
    if len(record.actions) > env.horizon:
        raise ValueError("snapshot action count exceeds horizon")
    try:
        for action in record.actions:
            env.step(action)
    except RuntimeError as error:
        raise ValueError("actions after native end") from error
    checked = env.snapshot()
    if canonical(asdict(checked)) != canonical(asdict(record)):
        raise ValueError("snapshot disagrees with complete native replay")
    if complete and not (checked.terminated or checked.truncated):
        raise ValueError("complete episode required")
    return checked


def config_from_dict(value):
    if type(value) is not dict or set(value) != set(BudgetConfig.__dataclass_fields__):
        raise ValueError("configuration fields differ")
    copied = dict(value)
    for key in ("values", "unit_costs", "refills"):
        if type(copied[key]) is not list:
            raise ValueError("JSON arrays required")
        copied[key] = tuple(copied[key])
    return BudgetEnv(**copied).config


def snapshot_from_dict(value, *, complete=False):
    if type(value) is not dict or set(value) != set(BudgetSnapshot.__dataclass_fields__):
        raise ValueError("snapshot fields differ")
    copied = dict(value)
    copied["config"] = config_from_dict(copied["config"])
    if type(copied["actions"]) is not list:
        raise ValueError("JSON action array required")
    copied["actions"] = tuple(copied["actions"])
    return validate_snapshot(BudgetSnapshot(**copied), complete=complete)
