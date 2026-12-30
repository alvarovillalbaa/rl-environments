"""Independent finite native consumer; no Lab imports or risk optimizer."""

import json
from rl_environments.disruptions import DisruptionEnv, DisruptionSnapshot, DisruptionTask


def main():
    payoffs = (((4, 3), (8, -8), (12, -24)), ((4, 3), (10, -10), (16, -32)))
    episodes = 0
    for w in range(8):
        for a in range(3):
            for b in range(3):
                e = DisruptionEnv(); e.reset(DisruptionTask(payoffs, w)); total = 0
                for leg, action in enumerate((a, b)):
                    o, r = e.step(action); total += r
                    assert r == payoffs[leg][action][int(bool(w & (1 << action)))]
                raw = json.loads(json.dumps(e.snapshot().to_dict())); parsed = DisruptionSnapshot.from_dict(raw)
                other = DisruptionEnv(); assert other.restore(parsed) == o and other.snapshot() == e.snapshot()
                assert total == sum(payoffs[i][r][int(bool(w & (1 << r)))] for i, r in enumerate((a, b)))
                episodes += 1
    print(json.dumps({'native_episodes': episodes, 'persistent_mask': True, 'prefix_replay': True,
                      'public_keys': ['payoffs', 'leg', 'last_route', 'last_blocked', 'terminated']}))


if __name__ == '__main__': main()
