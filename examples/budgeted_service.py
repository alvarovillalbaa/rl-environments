"""Independent resource accounting and native kernel consumer."""
from dataclasses import asdict
import json
from rl_environments.budget import BudgetEnv
from rl_environments.budget_conformance import enumerate_kernel, verify_kernel

env = BudgetEnv(values=(8, 2, 4), unit_costs=(1, 2, 1), refills=(0, 0, 2), budget=1)
env.reset(seed=17)
steps = [env.step(action) for action in (2, 0, 0)]
record = env.episode()
print(json.dumps({"reward": record.reward, "resource_cost": record.spent,
                  "received": record.received, "ever_violated": record.ever_violated,
                  "terminal_violation": record.spent > record.received,
                  "prefix_excess": record.prefix_excess,
                  "steps": [asdict(x) for x in steps],
                  "conformance": verify_kernel(enumerate_kernel(env.config))}, sort_keys=True))
