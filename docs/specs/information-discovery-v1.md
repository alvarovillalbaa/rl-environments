# Information discovery v1

`rl_environments.information` adds a bounded standard-library task for comparing
useful sensing with distracting stochastic observations. The environment owns
dynamics, conditional kernels, observations and replay. Consumers own beliefs,
exploration objectives, policies, task selection and performance claims.

`InformationConfig` contains exact `Fraction` probabilities `prior_zero` and
`sensor_accuracy` in [0,1], denominator at most 256, an integer `noise_values`
from 1 through 256 and integer horizon from 1 through 16. Configuration is frozen.

The hidden goal is a binary target, sampled at reset. Four actions remain legal
while active: 0 probes the target through a binary symmetric sensor; 1 samples
an independent uniform screen value; 2 commits target 0; 3 commits target 1.
The only reward is 1 for a correct commitment. Either commitment terminates,
including a wrong one with reward 0. A final-step commitment takes precedence
over truncation. An uncommitted probe/screen action at the horizon truncates
with zero reward. Before reset and after end, every action is masked.

The frozen public observation has only `kind`, `value`, `remaining` and `step`.
Reset gives kind `reset`, value None. Later observations expose only the last
action channel's outcome. Hidden target, reset seed, simulator state and oracle
probabilities are not observation fields. A consumer may receive the public
configuration and retain its own observation history; no belief updater or
learner is part of the native API.

`outcome_distribution(config,target,remaining,action)` is privileged model access.
It enumerates the exact one-step conditional law with `Fraction` probabilities,
including end flags and reward. Screen outcomes are identical for either target;
at sensor accuracy 1/2 the probe is also uninformative. These are ideal uniform
draw laws, distinct from a finite empirical seed sample.

Native replay uses counter-addressed Python PRNG substreams keyed by version,
seed, channel and occurrence index. Target, probe and screen channels have
separate labels. Inserting screen actions preserves the target and the nth
probe draw when both probes fit before the deadline. Different screen cardinality
also preserves these channels. This is reproducibility/isolation behavior, not
a cryptographic independence or uniformity proof over all possible seeds.

Snapshots are privileged immutable records with the complete action prefix,
configuration, seed, target, last observation, reward and end flags. Restore
reconstructs the entire native prefix and rejects disagreement before changing
state; another matching instance accepts the same record. The prefix determines
channel counters, so a mutable PRNG state is unnecessary. Validation establishes
replay consistency rather than historical authentication of the seed.

JSON readers require exact field sets, lists for action/probability arrays,
strict bounded integers and canonical reduced probability pairs. Bool aliases,
post-terminal suffixes and mismatched outcomes are rejected. Complete-episode
reading additionally requires termination or truncation. No previous native
module, metadata, dependency or console entry point changes.

For process handoff, use `snapshot_to_json` and `snapshot_from_json` from
`rl_environments.snapshot_json`. The shared envelope delegates validation
to this task's existing native replay. Use a separately retained packet
digest to select the saved prefix, and restore into a matching
`InformationEnv`. A policy that depends on earlier observations needs its
own public history or belief state.
[Snapshot transport contract](snapshot-json-v1.md) · A27 cross-process verification (local Lab record `docs/results/2026/11-21/information-snapshot-transport.md`)

The focused tests in `tests/unit/test_information.py` include exact conditional
kernels, lifecycle/leakage checks, channel isolation with an injected coupled
fault, invalid-action atomicity, complete JSON replay and atomic restore.
`examples/information_discovery.py` is an independent consumer without Lab.
The initial consumer belongs to Lab's A27 study; package/scientific acceptance
must retain separate exact-source and fresh-install receipts.
