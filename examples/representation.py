"""Independent installed consumer of the finite bit-control environment."""
from dataclasses import asdict
import json
from rl_environments.representation import BitConfig,BitControlEnv,snapshot_from_dict

count=0
for point in range(4):
    for goal in range(4):
        env=BitControlEnv(BitConfig(point,goal));env.reset(seed=3);total=0
        for action in [b for b in range(2) if (point^goal)&(1<<b)]+[2]:result=env.step(action);total+=result.reward
        assert result.terminated and total==10-(point^goal).bit_count();snapshot_from_dict(json.loads(json.dumps(asdict(env.snapshot()))),complete=True);count+=1
print(json.dumps({'solved_core_states':count,'exact_returns':True,'complete_replay':True}))
