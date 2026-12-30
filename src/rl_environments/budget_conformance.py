"""Exhaustive finite native transition kernels for resource-budget/v1."""
from dataclasses import asdict
import hashlib
import json

from .budget import BudgetConfig, BudgetEnv, canonical, config_from_dict


def enumerate_kernel(config):
    if type(config) is not BudgetConfig:
        raise ValueError("native BudgetConfig required")
    env = BudgetEnv(**asdict(config))
    env.reset(seed=0)
    frontier = {(0, 0): env.snapshot()}
    nodes, edges = [], []
    while frontier:
        following = {}
        for (clock, spent), snapshot in sorted(frontier.items()):
            observation = env.restore(snapshot)
            nodes.append([clock, spent, asdict(observation)])
            for action in range(3):
                env.restore(snapshot)
                result = env.step(action)
                edges.append([clock, spent, action, result.reward, result.resource_cost,
                              result.post_action_balance, result.violated, result.terminated, result.truncated])
                if not (result.terminated or result.truncated):
                    key = (clock + 1, result.observation.spent)
                    if key in following:
                        previous = env.restore(following[key])
                        if previous != result.observation:
                            raise AssertionError("public state depends on hidden history")
                    else:
                        following[key] = env.snapshot()
        frontier = following
    # Produce the same explicit JSON transport as an independently installed consumer.
    return json.loads(canonical({"schema": "resource-budget-kernel/v1",
                                 "config": asdict(config), "nodes": nodes, "edges": edges}))


def verify_kernel(value):
    if type(value) is not dict or set(value) != {"schema", "config", "nodes", "edges"}:
        raise ValueError("kernel fields differ")
    config = config_from_dict(value["config"])
    nodes, edges, frontier = [], [], {0}
    horizon = len(config.values)
    for clock in range(horizon):
        following = set()
        received = config.budget + sum(config.refills[:clock + 1])
        for spent in sorted(frontier):
            observation = {"step": clock, "remaining": horizon - clock, "value": config.values[clock],
                           "unit_cost": config.unit_costs[clock], "received": received, "spent": spent,
                           "balance": received - spent}
            nodes.append([clock, spent, observation])
            for action in range(3):
                cost = action * config.unit_costs[clock]
                balance = received - spent - cost
                terminated = clock + 1 == horizon
                truncated = not terminated and clock + 1 == config.time_limit
                edges.append([clock, spent, action, action * config.values[clock] / 2,
                              cost, balance, balance < 0, terminated, truncated])
                if not (terminated or truncated):
                    following.add(spent + cost)
        frontier = following
        if not frontier:
            break
    expected = {"schema": "resource-budget-kernel/v1", "config": asdict(config),
                "nodes": nodes, "edges": edges}
    if canonical(expected) != canonical(value):
        raise ValueError("kernel differs from independent resource-accounting table")
    return {"passed": True, "states": len(nodes), "transitions": len(edges),
            "kernel_sha256": hashlib.sha256(canonical(value)).hexdigest()}


def main():
    config = BudgetEnv(values=(8, 2, 4), unit_costs=(1, 2, 1), refills=(0, 0, 2), budget=1).config
    print(json.dumps(verify_kernel(enumerate_kernel(config)), sort_keys=True))


if __name__ == "__main__":
    main()
