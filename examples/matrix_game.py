"""Independent pure-strategy payoff and full-prefix replay consumer."""
import json
from rl_environments.matrix_game import MatrixGameEnv, snapshot_from_dict, snapshot_to_dict

for row in range(3):
    for col in range(3):
        env = MatrixGameEnv(); env.reset(seed=17); env.step('row', row)
        result = env.step('column', col)
        assert result.row_reward+result.column_reward == 0
        assert result.row_reward == env.config.payoffs[row][col]
        assert snapshot_from_dict(snapshot_to_dict(env.snapshot()), complete=True) == env.snapshot()
print(json.dumps({'pure_games': 9, 'zero_sum': True, 'replay_passed': True}))
