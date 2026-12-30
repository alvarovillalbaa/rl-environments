"""JSON conformance receipt for the native delayed-choice environment."""

import argparse
import json

from . import DelayedChoiceEnv, run_conformance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("conformance",))
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--time-limit", type=int)
    args = parser.parse_args()
    report = run_conformance(lambda: DelayedChoiceEnv(horizon=args.horizon, time_limit=args.time_limit))
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
