"""Independent four-symbol communication with an explicitly changed channel."""
import json
from rl_environments.cooperation import CooperationConfig, CooperationEnv, snapshot_from_dict, snapshot_to_dict

channel = (2, 0, 3, 1)
env = CooperationEnv(CooperationConfig(channel=channel))
successes = 0
for seed in range(32):
    private = env.reset(seed=seed)
    public = env.step('speaker', private.value).observation
    result = env.step('listener', channel.index(public.value))
    assert result.terminated and not result.truncated
    record = snapshot_from_dict(snapshot_to_dict(env.snapshot()), complete=True)
    assert record.total_reward == result.reward
    successes += result.reward
assert successes == 32
print(json.dumps({'episodes': 32, 'successes': successes, 'role_inputs_separate': True}))
