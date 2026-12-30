# Finite-task source verification

Last updated: 2026-11-16

Additive modules implement deterministic chain/v1 and switch/v1 tasks and their
native conformance suite. The original seven delayed-choice package/test/build
metadata files remain byte-identical to the initial study's frozen snapshot.
This source-stage receipt implies no package version/publication change or
installation proof; later installed acceptance is linked below.

## Executed checks

From the rl-environments checkout:

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p 'test_finite_tasks.py' -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/adversarial -p 'test_finite_conformance.py' -v
PYTHONPATH=src python3 -B -m rl_environments.finite_conformance --task chain
PYTHONPATH=src python3 -B -m rl_environments.finite_conformance --task switch
git diff --check
```

Observed: 13 unit tests passed and one adversarial test passed eight defect
subcases, four for each task. Both CLIs reported all six conformance checks
passing for seeds 0, 1, 17. Unit probes also covered limits 1, 2, 3, 4 and 8.
Reaching goal exactly at the limit terminates with reward 1; incomplete tasks
truncate with reward 0. Masks, rejected-action atomicity, snapshot isolation,
cross-instance restore and invalid-state rejection were exercised.

## Known-defect controls

The [adversarial variants](../../../../tests/adversarial/test_finite_conformance.py)
run each fault independently in chain and switch:

| Injected defect | Expected failing check |
| --- | --- |
| Reset retains elapsed transitions | `seeded_reset` |
| Restore replaces the saved state with the initial state | `snapshot_replay` |
| Successful transitions report zero reward | `termination_reward_semantics` |
| Live action mask hides legal action 0 | `action_masks_and_rejection` |

These are checker controls. The effect of a zero-reward fault on actual learning
is measured by Lab's separate three-task Monte Carlo study against independently
constructed clean evaluation environments. This component receipt does not
substitute checker failures for measured policy outcomes.

## Proof limits

The suite uses an independent transition table and one canonical path to each
reachable state/clock within a bound. It does not enumerate every historical
action sequence or prove absence of every hidden path dependence. These tasks
are deterministic and hold no RNG state; delayed-choice's random replay proof
retains its own receipt. Gymnasium adapters, parallel execution and broad RL
generality remain unverified.

These source checks used only Python's standard library and attempted no build
or install. Later offline acceptance under the approved task-scoped exception
verified a locked wheel, fresh isolated installation and native/console checks.
[Lab's report](../../../../../lab/docs/results/2026/11-16/rl-installed-acceptance.md)
and [receipt](../../../../../lab/docs/results/2026/11-16/rl-installed-acceptance-v1.json)
own that separate evidence; publication, pin changes and normal Git-URL
dependency resolution remain unproved.
The package file set has grown, so the finite-task consumer needs its own full
source lock. The earlier delayed-choice export and evidence remain historical.
