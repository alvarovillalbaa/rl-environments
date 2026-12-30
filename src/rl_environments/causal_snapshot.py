"""JSON fields for portable causal-discovery prefixes."""

from dataclasses import fields
from fractions import Fraction

from .causal import CausalDiscoveryEnv, CausalSnapshot, CopyModel, Forecast, Probe
from .environment import _validate_rng_state


_SNAPSHOT_KEYS = {field.name for field in fields(CausalSnapshot)}


def _fields(record, keys, label):
    if type(record) is not dict or record.keys() != keys:
        raise ValueError(f"invalid causal {label} fields")


def _array(value, label):
    if type(value) is not list:
        raise ValueError(f"JSON array required for causal {label}")
    return value


def _fraction(value):
    pair = _array(value, "fraction")
    if (len(pair) != 2 or any(type(number) is not int for number in pair)
            or pair[1] <= 0 or not 0 <= pair[0] <= pair[1]):
        raise ValueError("expected a causal fraction with integers and a positive denominator")
    result = Fraction(*pair)
    if pair != [result.numerator, result.denominator]:
        raise ValueError("expected a reduced causal fraction")
    return result


def _pair(value):
    return [value.numerator, value.denominator]


def _target(record):
    _fields(record, {"node", "value"}, "target")
    return Probe(**record)


def _action(record):
    kind = record.get("kind") if type(record) is dict else None
    if kind == "probe":
        _fields(record, {"kind", "node", "value"}, "probe")
        return Probe(record["node"], record["value"])
    if kind == "forecast":
        _fields(record, {"kind", "probabilities"}, "forecast")
        return Forecast(tuple(tuple(_fraction(pair) for pair in _array(row, "forecast row"))
                              for row in _array(record["probabilities"], "forecast")))
    raise ValueError("expected a causal probe or forecast")


def _action_record(action):
    if type(action) is Probe:
        return {"kind": "probe", "node": action.node, "value": action.value}
    return {"kind": "forecast", "probabilities": [[_pair(value) for value in row] for row in action.probabilities]}


def _validate(record):
    if type(record) is not CausalSnapshot:
        raise ValueError("expected a CausalSnapshot")
    _validate_rng_state(record.rng_state)
    receiver = CausalDiscoveryEnv(record.model, record.experiment_budget, record.query_nodes,
                                  record.targets, record.query_cost, record.time_limit)
    receiver.restore(record)


def snapshot_to_dict(record):
    """Emit a JSON-native record after checking its complete seeded prefix."""
    _validate(record)
    generator, words, gaussian = record.rng_state
    return {"version": record.version, "model": {"parents": list(record.model.parents)},
            "experiment_budget": record.experiment_budget, "query_nodes": list(record.query_nodes),
            "targets": [{"node": target.node, "value": target.value} for target in record.targets],
            "query_cost": _pair(record.query_cost), "time_limit": record.time_limit, "seed": record.seed,
            "actions": [_action_record(action) for action in record.actions],
            "rng_state": [generator, list(words), gaussian]}


def snapshot_from_dict(record):
    """Recover exact Fractions and verify the native state against seeded replay."""
    _fields(record, _SNAPSHOT_KEYS, "snapshot")
    _fields(record["model"], {"parents"}, "model")
    state = _array(record["rng_state"], "RNG state")
    if len(state) != 3:
        raise ValueError("invalid RNG state shape")
    generator, words, gaussian = state
    native = CausalSnapshot(
        version=record["version"], model=CopyModel(tuple(_array(record["model"]["parents"], "parents"))),
        experiment_budget=record["experiment_budget"],
        query_nodes=tuple(_array(record["query_nodes"], "query nodes")),
        targets=tuple(_target(target) for target in _array(record["targets"], "targets")),
        query_cost=_fraction(record["query_cost"]), time_limit=record["time_limit"], seed=record["seed"],
        actions=tuple(_action(action) for action in _array(record["actions"], "actions")),
        rng_state=(generator, tuple(_array(words, "RNG words")), gaussian),
    )
    _validate(native)
    return native
