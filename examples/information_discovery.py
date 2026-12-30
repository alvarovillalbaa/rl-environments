"""Independent probe/screen consumer; no Lab or learner dependency."""
from fractions import Fraction
import json

from rl_environments.information import InformationConfig, InformationEnv, outcome_distribution, snapshot_from_dict, snapshot_to_dict


def main():
    cfg = InformationConfig(sensor_accuracy=Fraction(1), horizon=4)
    checks = 0
    for seed in range(16):
        env = InformationEnv(cfg)
        env.reset(seed=seed)
        root = env.snapshot()
        env.step(1)
        clue = env.step(0).observation.value
        result = env.step(2+clue)
        assert result.reward == 1 and result.terminated
        snapshot_from_dict(snapshot_to_dict(env.snapshot()), complete=True)
        env.restore(root)
        assert env.step(0).observation.value == clue
        checks += 1
    assert outcome_distribution(cfg, 0, 4, 1) == outcome_distribution(cfg, 1, 4, 1)
    print(json.dumps({'passed': True, 'native_episodes': checks, 'student_imports': False}))


if __name__ == '__main__':
    main()
