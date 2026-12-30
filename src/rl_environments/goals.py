"""Finite hidden linear rewards, public comparisons and atomic prefix replay."""

from dataclasses import dataclass
import json


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("bounded integer required")
    return value


def feature(value):
    if type(value) is not tuple or len(value) != 2:
        raise ValueError("two-feature tuple required")
    return tuple(integer(x, 0, 4) for x in value)


def routes(value):
    if type(value) is not tuple or len(value) != 3:
        raise ValueError("three routes required")
    result = tuple(feature(x) for x in value)
    if len(set(result)) != 3:
        raise ValueError("distinct routes required")
    return result


@dataclass(frozen=True)
class RewardGoal:
    weights: tuple[int, int]

    def __post_init__(self):
        if type(self.weights) is not tuple or len(self.weights) != 2:
            raise ValueError("two goal weights required")
        tuple(integer(x, 0, 3) for x in self.weights)
        if self.weights == (0, 0):
            raise ValueError("nonzero reward goal required")


def reward(goal, point):
    if type(goal) is not RewardGoal:
        raise ValueError("reward goal required")
    return sum(a * b for a, b in zip(goal.weights, feature(point)))


def demonstration(goal, options):
    """Privileged deterministic expert: first route among equal maxima."""
    values = [reward(goal, x) for x in routes(options)]
    return values.index(max(values))


@dataclass(frozen=True)
class Compare:
    left: tuple[int, int]
    right: tuple[int, int]

    def __post_init__(self):
        feature(self.left)
        feature(self.right)
        if self.left == self.right:
            raise ValueError("distinct comparison features required")


@dataclass(frozen=True)
class Deploy:
    route: int

    def __post_init__(self):
        integer(self.route, 0, 2)


@dataclass(frozen=True)
class GoalObservation:
    routes: tuple[tuple[int, int], ...]
    remaining: int
    answer: int | None
    terminated: bool


def action_dict(action):
    if type(action) is Compare:
        return {"kind": "compare", "left": list(action.left), "right": list(action.right)}
    if type(action) is Deploy:
        return {"kind": "deploy", "route": action.route}
    raise ValueError("comparison or deployment action required")


def action_from_dict(value):
    if type(value) is not dict:
        raise ValueError("action record required")
    if set(value) == {"kind", "left", "right"} and value["kind"] == "compare":
        if type(value["left"]) is not list or type(value["right"]) is not list:
            raise ValueError("JSON feature lists required")
        return Compare(tuple(value["left"]), tuple(value["right"]))
    if set(value) == {"kind", "route"} and value["kind"] == "deploy":
        return Deploy(value["route"])
    raise ValueError("exact action schema required")


def observation_dict(observation):
    return {"routes": [list(x) for x in observation.routes], "remaining": observation.remaining,
            "answer": observation.answer, "terminated": observation.terminated}


@dataclass(frozen=True)
class GoalSnapshot:
    goal: RewardGoal
    options: tuple[tuple[int, int], ...]
    query_budget: int
    steps: tuple

    def to_dict(self):
        return {"version": "reward-goal/v1", "weights": list(self.goal.weights),
                "routes": [list(x) for x in self.options], "query_budget": self.query_budget,
                "steps": [{"action": action_dict(a), "observation": observation_dict(o),
                           "reward": r} for a, o, r in self.steps]}

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict or set(value) != {"version", "weights", "routes", "query_budget", "steps"}:
            raise ValueError("exact goal snapshot schema required")
        if value["version"] != "reward-goal/v1" or type(value["weights"]) is not list:
            raise ValueError("goal snapshot version/weights differ")
        if type(value["routes"]) is not list or any(type(x) is not list for x in value["routes"]):
            raise ValueError("JSON route lists required")
        if type(value["steps"]) is not list:
            raise ValueError("complete step list required")
        env = RewardGoalEnv()
        env.reset(RewardGoal(tuple(value["weights"])), tuple(tuple(x) for x in value["routes"]), value["query_budget"])
        for row in value["steps"]:
            if type(row) is not dict or set(row) != {"action", "observation", "reward"}:
                raise ValueError("exact prefix frame required")
            action = action_from_dict(row["action"])
            observation, outcome = env.step(action)
            expected = observation_dict(observation)
            # Dict equality alone would accept bools in integer-valued fields.
            if (type(row["reward"]) is not int or row["reward"] != outcome or
                    json.dumps(row["observation"], sort_keys=True) != json.dumps(expected, sort_keys=True)):
                raise ValueError("native goal prefix differs")
        return env.snapshot()


class RewardGoalEnv:
    """Query hidden reward comparisons, then deploy once on the public layout."""

    def __init__(self):
        self._goal = None

    def reset(self, goal, options, query_budget):
        if type(goal) is not RewardGoal:
            raise ValueError("explicit reward goal required")
        selected = routes(options)
        allowance = integer(query_budget, 0, 120)
        self._goal, self._routes, self._budget = goal, selected, allowance
        self._remaining, self._answer, self._terminated, self._steps = allowance, None, False, []
        return self.observation()

    def observation(self):
        if self._goal is None:
            raise ValueError("reset required")
        return GoalObservation(self._routes, self._remaining, self._answer, self._terminated)

    def step(self, action):
        before = self.observation()
        if before.terminated:
            raise ValueError("episode already terminated")
        if type(action) is Compare:
            if self._remaining == 0:
                raise ValueError("query allowance exhausted")
            delta = reward(self._goal, action.left) - reward(self._goal, action.right)
            self._remaining -= 1
            self._answer = (delta > 0) - (delta < 0)
            outcome = 0
        elif type(action) is Deploy:
            outcome = reward(self._goal, self._routes[action.route])
            self._terminated = True
            self._answer = None
        else:
            raise ValueError("comparison or deployment action required")
        observed = self.observation()
        self._steps.append((action, observed, outcome))
        return observed, outcome

    def snapshot(self):
        self.observation()
        return GoalSnapshot(self._goal, self._routes, self._budget, tuple(self._steps))

    def restore(self, snapshot):
        if type(snapshot) is not GoalSnapshot:
            raise ValueError("typed goal snapshot required")
        candidate = GoalSnapshot.from_dict(snapshot.to_dict())
        # Validation is complete before any live state is replaced.
        self._goal, self._routes, self._budget = candidate.goal, candidate.options, candidate.query_budget
        self._steps = list(candidate.steps)
        if candidate.steps:
            final = candidate.steps[-1][1]
            self._remaining, self._answer, self._terminated = final.remaining, final.answer, final.terminated
        else:
            self._remaining, self._answer, self._terminated = candidate.query_budget, None, False
        return self.observation()
