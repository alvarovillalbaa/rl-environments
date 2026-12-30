"""Independent goal navigation consumer; use installed Python -I -B or PYTHONPATH=src."""
from dataclasses import asdict
import json
from rl_environments.goal_grid import GoalGridEnv, relabel_episode, validate_relabel

env = GoalGridEnv(goal=(0, 2), horizon=4)
env.reset(seed=17)
for action in (0, 1, 0, 4):
    env.step(action)
source = env.episode()
result = validate_relabel(source, relabel_episode(source, goal=(1, 0), witness_step=3))
print(json.dumps({"source_failed": source.truncated, "terminated": result.episode.terminated,
                  "first_hit": result.first_hit_step, "certificate": asdict(result)}, sort_keys=True))
