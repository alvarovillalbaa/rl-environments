"""Independent standard-library comparison/reward/replay consumer."""

import json
from rl_environments.goals import Compare, Deploy, GoalSnapshot, RewardGoal, RewardGoalEnv

episodes = 0
for x in range(4):
    for y in range(4):
        if x or y:
            e = RewardGoalEnv()
            e.reset(RewardGoal((x, y)), ((4, 0), (0, 4), (3, 2)), 1)
            answer, _ = e.step(Compare((1, 0), (0, 1)))
            e.step(Deploy(0 if answer.answer >= 0 else 1))
            snapshot = GoalSnapshot.from_dict(json.loads(json.dumps(e.snapshot().to_dict())))
            other = RewardGoalEnv()
            assert other.restore(snapshot) == e.observation()
            episodes += 1
print(json.dumps({"native_episodes": episodes, "prefix_replay": True,
                  "public_keys": ["routes", "remaining", "answer", "terminated"]}))
