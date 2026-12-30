"""Versioned JSON for native environment snapshots."""

from dataclasses import asdict, fields
import json
from math import isfinite

from . import budget, causal_snapshot, cooperation, information, matrix_game, maze, resource_collection as collection
from .causal import CausalDiscoveryEnv, CausalSnapshot
from .disruptions import DisruptionEnv, DisruptionSnapshot, RouteObservation
from .environment import DelayedChoiceEnv, Snapshot
from .finite_tasks import FiniteTaskEnv, TaskSnapshot
from .goal_grid import VERSION as GOAL_GRID_VERSION, GoalEpisode, validate_episode


SCHEMA = "rl-environments/snapshot-json/v1"
MAX_BYTES = 16 * 1024
_NativeSnapshot = (Snapshot | TaskSnapshot | DisruptionSnapshot | GoalEpisode | budget.BudgetSnapshot
                   | collection.Snapshot | matrix_game.MatrixSnapshot | cooperation.CooperationSnapshot
                   | information.InformationSnapshot | maze.MazeSnapshot | CausalSnapshot)


def _keys(record, expected, detail):
    if type(record) is not dict or set(record) != set(expected):
        raise ValueError(f"invalid {detail} fields")


def _int(value, minimum, detail):
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {detail}")


def _collection_array(value, label):
    if type(value) is not list:
        raise ValueError(f"JSON array required for resource collection {label}")
    return tuple(value)


def _validate_collection(snapshot):
    if type(snapshot.version) is not str:
        raise ValueError("invalid resource collection snapshot version")
    env = collection.ResourceCollectionEnv(snapshot.board)
    env.restore(snapshot)
    return env.snapshot()


def _collection_snapshot(record):
    _keys(record, (field.name for field in fields(collection.Snapshot)), "resource collection snapshot")
    board, observation = record["board"], record["observation"]
    _keys(board, (field.name for field in fields(collection.Board)), "resource collection board")
    _keys(observation, (field.name for field in fields(collection.Observation)), "resource collection observation")
    walls = _collection_array(board["walls"], "walls")
    items = _collection_array(board["items"], "items")
    native_board = collection.Board(
        **{**board, "walls": tuple(_collection_array(cell, "wall cell") for cell in walls),
           "items": tuple(_collection_array(item, "item") for item in items)})
    native_observation = collection.Observation(
        **{**observation, "position": _collection_array(observation["position"], "position")})
    return _validate_collection(collection.Snapshot(
        **{**record, "board": native_board, "observation": native_observation,
           "start": _collection_array(record["start"], "start"),
           "actions": _collection_array(record["actions"], "actions")}))


def _snapshot(record, *, wire=False):
    if type(record) is not dict:
        raise ValueError("snapshot must be an object")
    version = record.get("version")
    if type(version) is not str:
        raise ValueError("invalid native snapshot version")
    if version == "disruption-route/v1":
        return DisruptionSnapshot.from_dict(record)
    if version == budget.VERSION:
        return budget.snapshot_from_dict(record)
    if version == collection.VERSION:
        return _collection_snapshot(record)
    if version == matrix_game.VERSION:
        return matrix_game.snapshot_from_dict(record)
    if version == cooperation.VERSION:
        return cooperation.snapshot_from_dict(record)
    if version == information.VERSION:
        return information.snapshot_from_dict(record)
    if version == maze.VERSION:
        return maze.snapshot_from_dict(record)
    if version == CausalDiscoveryEnv.version:
        return causal_snapshot.snapshot_from_dict(record)
    if version == GOAL_GRID_VERSION:
        _keys(record, (field.name for field in fields(GoalEpisode)), "goal grid snapshot")
        if (any(type(record[name]) is not list for name in ("start", "goal", "actions", "states"))
                or any(type(point) is not list for point in record["states"])):
            raise ValueError("JSON arrays required for goal grid snapshot")
        payload = GoalEpisode(**{**record, "start": tuple(record["start"]), "goal": tuple(record["goal"]),
                                 "actions": tuple(record["actions"]), "states": tuple(map(tuple, record["states"]))})
        return validate_episode(payload, complete=False)
    if version == "delayed-choice/v1":
        _keys(record, (field.name for field in fields(Snapshot)), "delayed-choice snapshot")
        _int(record["horizon"], 2, "snapshot horizon")
        if record["time_limit"] is not None:
            _int(record["time_limit"], 1, "snapshot time limit")
        probabilities = record["success_probabilities"]
        if (type(probabilities) not in (list, tuple) or len(probabilities) != 2 or
                any(type(p) not in (int, float) or not 0 <= p <= 1 for p in probabilities)):
            raise ValueError("invalid snapshot probabilities")
        env = DelayedChoiceEnv(record["horizon"], probabilities, record["time_limit"])
        rng_state = record["rng_state"]
        if wire and type(rng_state) is list and len(rng_state) == 3 and type(rng_state[1]) is list:
            rng_state = (rng_state[0], tuple(rng_state[1]), rng_state[2])
        payload = Snapshot(**{**record, "rng_state": rng_state,
                               "success_probabilities": env.success_probabilities if wire else probabilities})
    elif version in ("chain/v1", "switch/v1"):
        _keys(record, (field.name for field in fields(TaskSnapshot)), "finite task snapshot")
        _int(record["time_limit"], 1, "snapshot time limit")
        if record["task"] != version.split("/", 1)[0] or type(record["state"]) is not str:
            raise ValueError("snapshot task or state does not match its contract")
        env = FiniteTaskEnv(record["task"], record["time_limit"])
        payload = TaskSnapshot(**record)
    else:
        raise ValueError("unsupported native snapshot version")
    # Reachability, lifecycle and RNG checks belong to the owning environment.
    env.restore(payload)
    return payload


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON field: {name}")
        result[name] = value
    return result


def _nonfinite(_value):
    raise ValueError("JSON constants must be finite")


def _parse_float(token):
    value = float(token)
    if not isfinite(value):
        raise ValueError("snapshot JSON numbers must be finite")
    if value == 0.0:
        significand = token.lower().partition("e")[0]
        if any(digit in "123456789" for digit in significand):
            raise ValueError("snapshot JSON number underflows to zero")
    return value


def snapshot_to_json(snapshot: _NativeSnapshot) -> bytes:
    """Encode a native snapshot as deterministic UTF-8 JSON bytes."""
    if type(snapshot) is DisruptionSnapshot:
        receiver = DisruptionEnv()
        receiver.restore(snapshot)
        native = receiver.snapshot().to_dict()
    elif type(snapshot) in (Snapshot, TaskSnapshot):
        native = asdict(_snapshot(asdict(snapshot)))
    elif type(snapshot) is GoalEpisode:
        native = asdict(validate_episode(snapshot, complete=False))
    elif type(snapshot) is budget.BudgetSnapshot:
        native = asdict(budget.validate_snapshot(snapshot))
    elif type(snapshot) is collection.Snapshot:
        native = asdict(_validate_collection(snapshot))
    elif type(snapshot) is matrix_game.MatrixSnapshot:
        native = matrix_game.snapshot_to_dict(snapshot)
    elif type(snapshot) is cooperation.CooperationSnapshot:
        native = cooperation.snapshot_to_dict(snapshot)
    elif type(snapshot) is information.InformationSnapshot:
        native = information.snapshot_to_dict(snapshot)
    elif type(snapshot) is maze.MazeSnapshot:
        native = asdict(maze.validate_snapshot(snapshot))
    elif type(snapshot) is CausalSnapshot:
        native = causal_snapshot.snapshot_to_dict(snapshot)
    else:
        raise ValueError("expected a supported native snapshot")
    return _encode_envelope(native)


def export_disruption_json(source: DisruptionEnv) -> bytes:
    """Encode the prefix already generated by a live native disruption environment."""
    if type(source) is not DisruptionEnv:
        raise ValueError("live disruption source required")
    return _encode_envelope(source.snapshot().to_dict())


def _encode_envelope(native):
    if type(native["version"]) is not str:
        raise ValueError("invalid native snapshot version")
    raw = json.dumps({"schema": SCHEMA, "snapshot": native}, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > MAX_BYTES:
        raise ValueError("snapshot JSON exceeds byte limit")
    return raw


def _decode_envelope(raw):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected nonempty snapshot JSON bytes within byte limit")
    try:
        envelope = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                              parse_constant=_nonfinite, parse_float=_parse_float)
    except (UnicodeDecodeError, RecursionError) as exc:
        raise ValueError("invalid snapshot JSON") from exc
    _keys(envelope, ("schema", "snapshot"), "snapshot envelope")
    if envelope["schema"] != SCHEMA:
        raise ValueError("unsupported snapshot JSON schema")
    return envelope["snapshot"]


def snapshot_from_json(raw: bytes) -> _NativeSnapshot:
    """Validate the byte envelope and native state before returning a snapshot."""
    return _snapshot(_decode_envelope(raw), wire=True)


def restore_disruption_json(receiver: DisruptionEnv, raw: bytes) -> RouteObservation:
    """Decode and restore a disruption packet with one native validation replay."""
    if type(receiver) is not DisruptionEnv:
        raise ValueError("disruption receiver required")
    return receiver.restore_dict(_decode_envelope(raw))
