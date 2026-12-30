"""Generate, serialize, independently consume and execute a certified maze."""
from dataclasses import asdict
import json
from rl_environments.maze import generate_maze,generated_from_dict,canonical,MazeEnv,verify_certificate

produced=generate_maze(seed=17,level=3,size=5)
task=generated_from_dict(json.loads(canonical(asdict(produced))))
env=MazeEnv(task.config);env.reset(seed=0)
for action in task.certificate.actions:env.step(action)
record=env.episode()
print(json.dumps({'passed':record.terminated,'task':asdict(task),'native_reward':record.total_reward,
                  'solution':verify_certificate(task.config,task.certificate)},sort_keys=True))
