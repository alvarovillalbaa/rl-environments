# Native snapshot JSON

Last updated: 2026-11-25

`rl_environments.snapshot_json` provides deterministic UTF-8 JSON for
`delayed-choice/v1`, `chain/v1`, `switch/v1`, `disruption-route/v1`,
`goal-grid/v1`, `resource-budget/v1`, `resource-collection/v1`,
`matrix-game/v1`, `cooperation-signaling/v1`, `information-discovery/v1`,
`solvable-maze/v1`, and `causal-discovery/v1`.
The envelope contains
`schema` (`rl-environments/snapshot-json/v1`) and `snapshot`. The snapshot
contains the declared native fields for its version. Encode with
`snapshot_to_json` and decode with `snapshot_from_json`.

```python
from rl_environments import DelayedChoiceEnv
from rl_environments.snapshot_json import snapshot_from_json, snapshot_to_json

producer = DelayedChoiceEnv()
producer.reset(seed=50000)
producer.step(0)
message = snapshot_to_json(producer.snapshot())

receiver = DelayedChoiceEnv()
receiver.restore(snapshot_from_json(message))
for action in (1, 0, 1):
    result = receiver.step(action)
assert result.terminated and result.reward == 0.0
```

For delayed-choice, finite tasks, Goal Grid, Resource Budget, and Resource Collection,
configure the receiver using the task contract before restoring the decoded snapshot. A valid packet sent to a
receiver with a different task or limit raises `ValueError` and preserves
the receiver's current state. Ended snapshots retain their action mask and
reject further steps.

The codec requires all native fields and a maximum of 16 KiB per packet.
Duplicate keys, unknown schema or native versions, nonfinite constants,
unexpected field types and unreachable clock or end states are rejected.
JSON numbers with a decimal point or exponent use binary floating-point
rounding. The reader rejects a token that overflows to infinity or whose
nonzero significand underflows to zero. Exact zero spellings such as
`0e-999` and finite subnormal results are accepted where the native field
type and value permit them.
[Worked zero-reward prefix](../references/theory.md#when-a-decimal-reward-rounds-to-zero)

Delayed choice preserves the full version-3 `Random` state, including its
624 32-bit words, index and any cached Gaussian. The state tuple lets a
receiver continue from the recorded point in the random stream.
[Python Random state documentation](https://docs.python.org/3/library/random.html#random.getstate) ·
[CPython state representation](https://github.com/python/cpython/blob/v3.14.7/Modules/_randommodule.c)

Delayed-choice native restore and the encoder require the exact snapshot
representation produced by the environment. The version, words and cursor
are native integers, the state container and its word sequence are tuples,
and a cached Gaussian is absent or a finite float. The native configuration
uses integer clocks and a tuple of float probabilities. The decoder converts
JSON arrays to tuples and valid numeric probabilities to floats, then runs
the same native validator. Boolean values cannot stand in for numeric fields.
[Worked cursor and credit example](../references/theory.md#the-cursor-selects-the-draw-used-for-credit)

Native restore and both codec directions reject states where the first word's
high bit and the remaining 623 words are all zero. A nonzero cursor or low
bits in the first word cannot prevent the next state refresh from producing
zeros. These checks apply to the existing snapshot version.
[Why this matters for paired returns](../references/theory.md#restoring-randomness-creates-a-controlled-comparison)

For [Goal Grid](goal-grid-v1.md), both endpoints need support for its
version. The packet can hold the reset state, a running prefix, or an
ended episode. The decoder converts the action and
coordinate arrays to immutable tuples and validates the full prefix with
native replay. Restore checks the receiving start, goal and horizon.
Standalone episode and hindsight certificate readers require a completed
source episode. Pass a separately retained digest when the receiver needs
to identify a particular saved prefix.
[Worked Goal Grid branch](../references/theory.md#branch-a-saved-goal-grid-prefix)

For [Solvable Maze](solvable-maze-v1.md), both codec directions validate the
configuration and replay actions to recover position, reward and end flags.
Reset, active, terminated and truncated snapshots all round-trip. Restore
requires the receiver's full configuration to match, including walls and
horizon. The saved prefix retains collisions because they consume moves
and incur a step penalty. The generator's shortest-path certificate belongs
to the task artifact. The episode packet carries the actual run's seed and
action prefix.
[Worked maze branch](../references/theory.md#resume-a-maze-with-the-clock-and-return-intact)

For [Resource Budget](resource-budget-v1.md), the packet carries the native
configuration, action prefix, reward and resource accumulators, overspend
history, and end flags. Both codec directions use the budget replay validator.
The reader reconstructs each action before accepting the saved accumulators.
Restore requires the receiver's values, costs, budget, refills and time limit
to match. Reset, active, naturally ended and truncated states can all be
transported.
[Worked refill and replay example](../references/theory.md#preserve-overspending-after-a-refill)

For [Resource Collection](resource-collection-v1.md), the packet binds the
board, including ordered items, seed, start, actions, position, collected
bit mask and remaining moves. Both codec directions replay the actions
with the native environment and check the resulting observation. The
receiver requires its board, item order and horizon to match. Reset,
running and ended snapshots all round-trip. Scores and policy state
remain the consumer's responsibility.
[Worked collection and reward example](../references/theory.md#resume-one-shot-collection-from-a-saved-prefix)

For [Matrix Game](matrix-game-v1.md) and [Cooperation](cooperation-signaling-v1.md),
both codec directions use the owning task's native snapshot converter and
validate the complete action prefix. The recorded configuration includes the
payoff table or channel mapping. Restore requires the same configuration on
the receiver. The packet retains the row commitment or hidden target across
the handoff to the second actor. Reset, active, naturally ended, and truncated
states all round-trip. Treat the packet as privileged simulator state.
[Worked second-actor example](../references/theory.md#resume-when-two-private-states-look-the-same)

For [Information Discovery](information-discovery-v1.md), the packet carries
the version, exact configuration, seed, full action prefix, hidden target,
last observation, reward and end flags. Probabilities are reduced integer
pairs `[numerator, denominator]`. The native validator replays the prefix and
reconstructs the per-channel occurrence counts. A receiver configured with
the same task can resume a reset or active packet and restore either kind of
ending. Keep the simulator packet private and save policy memory separately
when replay must also regenerate the policy's actions.
[Worked probe history](../references/theory.md#resume-probes-and-reconstruct-beliefs)

For [Causal Discovery](causal-discovery-v1.md), the packet carries model
parents, the query and target configuration, the seed, the action
prefix, and the full random state. A target probe has fields `node`
and `value`. The action prefix uses tagged `probe` and `forecast`
objects. A probe has `node` and `value`, which are both null for
natural observation. A forecast has a `probabilities` array in row order
by target and column order by node. Probabilities and query cost use
reduced `[numerator, denominator]` integer pairs with positive
denominators.

Both codec directions reconstruct the native values and verify the
retained RNG state against seeded action replay. A receiver must
independently select the same environment configuration before restoring
the packet. A probe draws from the random stream. A terminal forecast
uses exact marginal scores and leaves the RNG state at the prior probe
boundary. Reset, active, terminated and truncated packets all use the
same envelope and 16 KiB cap.
[Worked causal forecast replay](../references/causal-discovery.md#resume-the-same-probes-under-different-mechanisms)

For [disruption routing](disruption-route-v1.md), the native record contains
the task payoff layout, the persistent weather mask and each complete frame.
A fresh `DisruptionEnv` can restore a decoded routing packet directly.
Both sender and receiver need support for the `disruption-route/v1`
discriminator. The codec checks native replay consistency. A caller
that needs to bind the packet to a particular run must also check the
expected packet identity.

Use `restore_disruption_json(receiver, raw)` when the receiver should resume
immediately. It parses the envelope and replays the native frames once in a
temporary environment. After every frame matches, it installs the resulting
state and returns the public observation. A malformed packet leaves the
receiver's existing state intact. Use `snapshot_from_json(raw)` when the caller
needs a detached snapshot value.

Use `export_disruption_json(source)` to capture a prefix from an initialized
native `DisruptionEnv`. It serializes the frames already produced by that
environment. The packet has the same canonical bytes as encoding its
snapshot and makes zero simulator calls. The detached `snapshot_to_json`
entry point still validates its input. A caller can retain an exported
root or one-step prefix as the factual episode advances and restore it on
the receiver when a branch is needed.

Snapshot bytes contain privileged episode state. Keep them in the snapshot
and worker interface. The Lab verification (local Lab record `docs/results/2026/11-19/snapshot-process-replay-study.md`)
checks independent producer and receiver processes using CPython 3.11.16
and 3.14.7. That matrix establishes compatibility for those versions and
the declared native tasks.
