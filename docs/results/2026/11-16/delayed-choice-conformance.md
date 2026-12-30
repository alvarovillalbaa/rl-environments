# Delayed-choice source verification

Last updated: 2026-11-16

Version 0.1.0 adds executable standard-library dynamics and a task-specific
conformance suite. Existing source-provenance records remain unchanged.

## Executed checks

From the rl-environments checkout:

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/adversarial -v
PYTHONPATH=src python3 -B -m rl_environments conformance
git diff --check
```

Observed: 15 unit tests passed, plus one adversarial test containing twelve defect
subcases. The JSON CLI reported all nine checks passing for seeds 0, 1, 17.
Unit checks also ran conformance with time limits 1, 2, 4, 5 and no limit.
The environment uses no external datasets, services, model weights or GPU stack.

## Defect injection

The executable variants are in
[the adversarial test](../../../../tests/adversarial/test_conformance.py).
Each known defect was rejected by its expected check:

| Injected defect | Expected failing check | Consequence for a consumer |
| --- | --- | --- |
| Reset retains the previous clock | `seeded_reset` | Later episodes have a different length or never reach reward. |
| Instances share an RNG | `episode_isolation` | Another rollout changes a run's random outcomes. |
| Restore reseeds instead of restoring RNG | `snapshot_replay` | Counterfactual branches lose common randomness. |
| Mask hides legal action 1 | `action_masks_and_rejection` | A trainer cannot explore the better initial action. |
| Invalid inputs are coerced into legal actions | `action_masks_and_rejection` | Invalid-policy outputs silently alter trajectories. |
| Steps accepted after the end | `action_masks_and_rejection` | Consumers can count nonexistent transitions. |
| Truncation reported as termination | `termination_and_truncation` | Consumers apply the wrong bootstrap/end rule. |
| Initial choice appears in observations | `observation_visibility` | Inputs violate the declared observation contract. |
| Terminal reward comes from a distractor | `distractor_invariance` | Credit is assigned to a causally irrelevant action. |
| Snapshot returns aliased mutable state | `snapshot_replay` | Saved branch state changes as the simulator advances. |
| Every terminal reward is zero | `reward_and_oracle` | A genuine first-action effect disappears from sampled learning data. |
| Oracle returns the wrong success probability | `reward_and_oracle` | Assigned credit is compared with an invalid reference. |

These are detected implementation defects and their concrete semantic effects.
This receipt does not claim a measured learning degradation for every variant;
the paired learning comparison belongs to Lab's separate study.

## Proof limits

Checks ran against source via an explicit `PYTHONPATH`, without sibling imports.
At this source-check stage, wheel construction and fresh installation were not
run because Storage Guard rejected allocation. Subsequent offline acceptance
under an explicit task exception verified the locked local wheel and fresh
isolated installation; see [Lab's report](../../../../../lab/docs/results/2026/11-16/rl-installed-acceptance.md)
and [receipt](../../../../../lab/docs/results/2026/11-16/rl-installed-acceptance-v1.json).
The later proof does not imply publication, pin changes or normal Git-URL
dependency resolution.

The suite covers a native delayed-choice/v1 interface, not arbitrary Gymnasium
environments. Seeds and action paths are finite probes. Python's `random.Random`
state format is part of this version's replay context; replay across different
Python implementations/versions is not established. No learned model, broad RL
generalization, real-world task result, or scientific release is established by
these checks.
