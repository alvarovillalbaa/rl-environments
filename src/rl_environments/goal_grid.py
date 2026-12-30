"""Deterministic goal navigation and native, first-hit hindsight certificates.

Certificates establish replay consistency, not signature authenticity or trust.
"""

from dataclasses import asdict, dataclass
import hashlib
import json


OFFSETS = ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0))
VERSION = "goal-grid/v1"
CHECKER = "goal-prefix-relabel/v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _point(value):
    if type(value) is not tuple or len(value) != 2 or any(type(x) is not int or abs(x) > 64 for x in value):
        raise ValueError("expected an integer coordinate tuple within [-64,64]")
    return value


@dataclass(frozen=True)
class GoalObservation:
    position: tuple[int, int]
    goal: tuple[int, int]
    remaining: int


@dataclass(frozen=True)
class GoalStep:
    observation: GoalObservation
    reward: float
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class GoalEpisode:
    version: str
    start: tuple[int, int]
    goal: tuple[int, int]
    horizon: int
    seed: int
    actions: tuple[int, ...]
    states: tuple[tuple[int, int], ...]
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class GoalRelabel:
    checker: str
    source_sha256: str
    witness_step: int
    first_hit_step: int
    episode: GoalEpisode
    relabeled_sha256: str


class GoalGridEnv:
    """Five-action lattice; goal termination precedes the external time limit."""

    version = VERSION

    def __init__(self, *, start=(0, 0), goal=(1, 0), horizon=8):
        _point(start)
        _point(goal)
        if any(abs(x) > 16 for x in start + goal) or start == goal:
            raise ValueError("distinct start/goal coordinates must be within [-16,16]")
        if type(horizon) is not int or not 1 <= horizon <= 32:
            raise ValueError("horizon must be an integer in [1,32]")
        self._config = (start, goal, horizon)
        self._record = None

    @property
    def start(self):
        return self._config[0]

    @property
    def goal(self):
        return self._config[1]

    @property
    def horizon(self):
        return self._config[2]

    def _observation(self):
        r = self._record
        return GoalObservation(r.states[-1], r.goal, r.horizon - len(r.actions))

    def reset(self, *, seed):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0,2**63)")
        self._record = GoalEpisode(VERSION, self.start, self.goal, self.horizon, seed, (), (self.start,), False, False)
        return self._observation()

    def action_mask(self):
        active = self._record is not None and not (self._record.terminated or self._record.truncated)
        return (active,) * 5

    def step(self, action):
        if type(action) is not int or not 0 <= action < 5:
            raise ValueError("action must be an integer in [0,4]")
        if not self.action_mask()[action]:
            raise RuntimeError("reset required before stepping a new episode")
        r = self._record
        dx, dy = OFFSETS[action]
        x, y = r.states[-1]
        position = (x + dx, y + dy)
        actions = r.actions + (action,)
        terminated = position == r.goal
        truncated = not terminated and len(actions) == r.horizon
        self._record = GoalEpisode(VERSION, r.start, r.goal, r.horizon, r.seed,
                                   actions, r.states + (position,), terminated, truncated)
        return GoalStep(self._observation(), float(terminated), terminated, truncated)

    def snapshot(self):
        if self._record is None:
            raise RuntimeError("reset required before snapshot")
        return self._record

    def restore(self, snapshot):
        checked = validate_episode(snapshot, complete=False)
        if (checked.start, checked.goal, checked.horizon) != self._config:
            raise ValueError("snapshot configuration mismatch")
        self._record = checked
        return self._observation()

    def episode(self):
        r = self.snapshot()
        if not (r.terminated or r.truncated):
            raise RuntimeError("episode must be complete")
        return r


def validate_episode(record, *, complete=True):
    """Strict typed replay, including the entire original source before relabeling."""
    if type(record) is not GoalEpisode or type(record.version) is not str or record.version != VERSION:
        raise ValueError("episode schema/version mismatch")
    _point(record.start)
    _point(record.goal)
    if type(record.actions) is not tuple or type(record.states) is not tuple:
        raise ValueError("immutable episode arrays required")
    if type(record.terminated) is not bool or type(record.truncated) is not bool:
        raise ValueError("boolean end flags required")
    env = GoalGridEnv(start=record.start, goal=record.goal, horizon=record.horizon)
    env.reset(seed=record.seed)
    if len(record.actions) > record.horizon or len(record.states) != len(record.actions) + 1:
        raise ValueError("invalid episode lengths")
    for point in record.states:
        _point(point)
    try:
        for action in record.actions:
            env.step(action)
    except RuntimeError as error:
        raise ValueError("actions after episode end") from error
    checked = env.snapshot()
    if canonical(asdict(checked)) != canonical(asdict(record)):
        raise ValueError("episode disagrees with native replay")
    if complete and not (checked.terminated or checked.truncated):
        raise ValueError("complete episode required")
    return checked


def episode_from_dict(value):
    if type(value) is not dict or set(value) != set(GoalEpisode.__dataclass_fields__):
        raise ValueError("invalid episode fields")
    value = dict(value)
    for field in ("start", "goal", "actions", "states"):
        if type(value[field]) is not list:
            raise ValueError("JSON arrays required")
        value[field] = tuple(value[field])
    value["states"] = tuple(tuple(x) if type(x) is list else x for x in value["states"])
    return validate_episode(GoalEpisode(**value))


def relabel_episode(source, *, goal, witness_step):
    source = validate_episode(source)
    _point(goal)
    if type(witness_step) is not int or not 1 <= witness_step <= len(source.actions):
        raise ValueError("invalid witness index")
    if goal == source.start or source.states[witness_step] != goal:
        raise ValueError("goal must be achieved at the declared noninitial witness")
    first = source.states.index(goal)
    env = GoalGridEnv(start=source.start, goal=goal, horizon=source.horizon)
    env.reset(seed=source.seed)
    for action in source.actions[:first]:
        env.step(action)
    episode = env.episode()
    return GoalRelabel(CHECKER, digest(asdict(source)), witness_step, first, episode, digest(asdict(episode)))


def validate_relabel(source, candidate):
    if type(candidate) is not GoalRelabel or type(candidate.episode) is not GoalEpisode:
        raise ValueError("relabel record required")
    validate_episode(candidate.episode)
    if type(candidate.first_hit_step) is not int:
        raise ValueError("integer first hit required")
    expected = relabel_episode(source, goal=candidate.episode.goal, witness_step=candidate.witness_step)
    if canonical(asdict(candidate)) != canonical(asdict(expected)):
        raise ValueError("relabel certificate/source mismatch")
    return expected


def relabel_from_dict(source, value):
    if type(value) is not dict or set(value) != set(GoalRelabel.__dataclass_fields__):
        raise ValueError("invalid certificate fields")
    value = dict(value)
    value["episode"] = episode_from_dict(value["episode"])
    return validate_relabel(source, GoalRelabel(**value))
