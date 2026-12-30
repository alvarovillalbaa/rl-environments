"""Two-leg routing with persistent private disruption bits and strict replay."""

from dataclasses import dataclass


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("bounded integer required")
    return value


def layout(value):
    if type(value) is not tuple or len(value) != 2:
        raise ValueError("two payoff legs required")
    for leg in value:
        if type(leg) is not tuple or len(leg) != 3:
            raise ValueError("three routes per leg required")
        for pair in leg:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("open/blocked payoff pair required")
            tuple(integer(v, -64, 64) for v in pair)
            if pair[1] > pair[0]:
                raise ValueError("blocked payoff exceeds open payoff")
    return value


@dataclass(frozen=True)
class DisruptionTask:
    payoffs: tuple
    weather: int

    def __post_init__(self):
        layout(self.payoffs)
        integer(self.weather, 0, 7)


@dataclass(frozen=True)
class RouteObservation:
    payoffs: tuple
    leg: int
    last_route: int | None
    last_blocked: bool | None
    terminated: bool


def observation_dict(value):
    return {"payoffs": [[list(p) for p in leg] for leg in value.payoffs],
            "leg": value.leg, "last_route": value.last_route,
            "last_blocked": value.last_blocked, "terminated": value.terminated}


def _fields_match(value, fields):
    return type(value) is dict and all(type(key) is str for key in value) and value.keys() == fields


def _same_value(value, expected):
    if type(value) is not type(expected):
        return False
    if type(expected) is dict:
        return _fields_match(value, expected.keys()) and all(_same_value(value[key], item) for key, item in expected.items())
    if type(expected) in (tuple, list):
        return len(value) == len(expected) and all(_same_value(a, b) for a, b in zip(value, expected))
    if type(expected) is RouteObservation:
        return _same_value(vars(value), vars(expected))
    return value == expected


@dataclass(frozen=True)
class DisruptionSnapshot:
    task: DisruptionTask
    steps: tuple

    def to_dict(self):
        return {"version": "disruption-route/v1", "weather": self.task.weather,
                "payoffs": [[list(p) for p in leg] for leg in self.task.payoffs],
                "steps": [{"action": a, "observation": observation_dict(o), "reward": r}
                          for a, o, r in self.steps]}

    @classmethod
    def from_dict(cls, value):
        return _replay_record(value).snapshot()


class DisruptionEnv:
    """Choose a route twice; its weather bit persists across the two legs.

    Task construction and the distribution over the eight masks are caller
    capabilities. Observations expose only the chosen route's outcome.
    """

    def __init__(self):
        self._task = None

    def reset(self, task):
        if type(task) is not DisruptionTask:
            raise ValueError("explicit disruption task required")
        self._task, self._steps = task, []
        return self.observation()

    def observation(self):
        if self._task is None:
            raise ValueError("reset required")
        last_route = self._steps[-1][0] if self._steps else None
        blocked = bool(self._task.weather & (1 << last_route)) if last_route is not None else None
        return RouteObservation(self._task.payoffs, len(self._steps), last_route,
                                blocked, len(self._steps) == 2)

    def step(self, action):
        before = self.observation()
        integer(action, 0, 2)
        if before.terminated:
            raise ValueError("episode already terminated")
        blocked = bool(self._task.weather & (1 << action))
        r = self._task.payoffs[before.leg][action][int(blocked)]
        o = RouteObservation(self._task.payoffs, before.leg + 1, action,
                             blocked, before.leg == 1)
        self._steps.append((action, o, r))
        return o, r

    def snapshot(self):
        self.observation()
        return DisruptionSnapshot(self._task, tuple(self._steps))

    def restore_dict(self, value):
        """Replay a dictionary prefix once and replace live state after validation."""
        candidate = _replay_record(value)
        self._task, self._steps = candidate._task, candidate._steps
        return self.observation()

    def restore(self, snapshot):
        if (type(snapshot) is not DisruptionSnapshot or type(snapshot.task) is not DisruptionTask
                or type(snapshot.steps) is not tuple or len(snapshot.steps) > 2):
            raise ValueError("typed disruption snapshot required")
        candidate = DisruptionEnv()
        candidate.reset(DisruptionTask(snapshot.task.payoffs, snapshot.task.weather))
        for frame in snapshot.steps:
            if type(frame) is not tuple or len(frame) != 3:
                raise ValueError("complete typed disruption frame required")
            action, observation, reward = frame
            if not _same_value((observation, reward), candidate.step(action)):
                raise ValueError("native disruption prefix differs")
        self._task, self._steps = candidate._task, candidate._steps
        return self.observation()


def _replay_record(value):
    if not _fields_match(value, {"version", "weather", "payoffs", "steps"}):
        raise ValueError("exact disruption snapshot required")
    if (type(value["version"]) is not str or value["version"] != "disruption-route/v1"
            or type(value["steps"]) is not list or len(value["steps"]) > 2):
        raise ValueError("disruption version/steps differ")
    payoffs = value["payoffs"]
    if (type(payoffs) is not list or any(type(leg) is not list for leg in payoffs) or
            any(type(pair) is not list for leg in payoffs for pair in leg)):
        raise ValueError("JSON payoff lists required")
    task = DisruptionTask(tuple(tuple(tuple(pair) for pair in leg) for leg in payoffs), value["weather"])
    env = DisruptionEnv()
    env.reset(task)
    for frame in value["steps"]:
        if not _fields_match(frame, {"action", "observation", "reward"}):
            raise ValueError("complete disruption frame required")
        observation, reward = env.step(frame["action"])
        if not _same_value((frame["observation"], frame["reward"]), (observation_dict(observation), reward)):
            raise ValueError("native disruption prefix differs")
    return env
