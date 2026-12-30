# Goal grid and verified hindsight prefixes

Last updated: 2026-11-17

`rl_environments.goal_grid.GoalGridEnv` owns a deterministic five-action lattice.
Actions 0–4 are east, west, north, south and wait. Distinct start and goal integer
coordinate tuples lie in [-16,16]; horizon is 1–32. The lattice has no walls or
clamping. Observations expose position, goal and remaining budget. Seed is an
exact integer in [0,2**63), recorded without consuming randomness.

The first goal hit rewards 1 and terminates. Every other step rewards 0; an
unfinished horizon truncates. Goal termination takes precedence on the last
step. Masks enable all five actions during an episode and disable all before
reset and after end. Invalid actions/configuration preserve live state.

Immutable `GoalEpisode` snapshots contain version, configuration, seed, actions,
all visited states and strict boolean end flags. `restore` replays the entire
candidate before committing state. Partial snapshots are allowed for branching;
`episode` and `validate_episode` require complete records by default. Public JSON
readers validate exact fields and native replay rather than coercing bools into
integers. Neither snapshots nor future achieved states belong in policy input.

Use the [snapshot JSON codec](snapshot-json-v1.md) to transfer an unfinished
prefix, then restore it into a receiver configured for the same start, goal
and horizon. The standalone episode reader requires a completed episode.

`relabel_episode(source, goal=..., witness_step=...)` first validates the complete
original episode, then requires the goal to occur at that future witness. It
rejects the initial state as a new goal and retains only the action prefix through
the first occurrence, recomputing rewards and end semantics by native replay.
The new goal must satisfy the same bounded configuration contract. A later
revisit cannot keep an invalid post-success suffix. Certificates bind checker
version, complete source digest, witness, first hit and resulting episode digest.
`validate_relabel` and `relabel_from_dict` recompute this relationship before use.
These unsigned digests establish local consistency; they do not establish a
trusted signer, anti-replay service or adversarial authenticity.

The component makes no goal-split or replay-pool policy. Lab's
A22 consumer (local Lab record `experiments/hindsight_replay/README.md`) owns those
choices, tabular training, representation controls and evidence. Existing runtime
modules, metadata and composition pins are retained. Run the independent
`examples/goal_relabel.py` and the focused T1/T2 `tests/unit/test_goal_grid.py`.
