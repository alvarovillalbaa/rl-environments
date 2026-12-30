# Bounded snapshot conformance

Last updated: 2026-11-19

Use `rl_environments.snapshot_conformance.run_snapshot_conformance` with a
factory for `delayed-choice`, `chain`, or `switch`. A cold target receives
`restore` before its first reset. A used target has already stepped a
different episode. Both contexts must return the declared public observation
and restore the complete private payload, including the clock, action masks,
end state and local RNG when the task uses one.

For each seed, the checker enumerates every legal action prefix, including
empty prefixes and ended episodes. It compares both action values after
restore against the task reference. A legal action must produce the expected
transition and next snapshot. Masked and ended actions must fail atomically.
Invalid version, configuration and clock or RNG payloads must leave a used
target unchanged. The checker verifies a restored worker can step without
changing the instance that supplied its snapshot.

The case bound counts legal prefixes across the supplied seeds. The check
raises an error if exhaustive enumeration would exceed that bound. For
example, both actions remain legal until the four-move delayed-choice task
ends, yielding `1 + 2 + 4 + 8 + 16 = 31` prefixes per seed. In a two-move
chain, prefix `(1, 1)` reaches goal and must still be terminal when restored
before reset. Prefix `(0, 0)` exhausts the same clock and must stay truncated.
Both snapshots mask both actions and reject another step.

```sh
PYTHONPATH=src python3 -B -m rl_environments.snapshot_conformance --task delayed-choice
PYTHONPATH=src python3 -B -m rl_environments.snapshot_conformance --task chain --time-limit 2
```

The result contains the full number of planned prefix cases and separate
checks for cold restore, used targets and atomic rejection. A failed check
reports its first seed and prefix. These checks cover the declared tasks,
configuration and seeds. Other environment adapters, persisted formats and
cross-process transport require their own validation.
