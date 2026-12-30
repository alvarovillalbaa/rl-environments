# matrix-game/v1

A deterministic zero-sum matrix task with two concealed commitments.
`MatrixConfig` accepts an immutable square integer payoff matrix of size 2–8,
entries -16..16, and time limit 1/2. The default is the three-action cycle.
The row player receives A[row,column]; the column player receives its negative.
The native contract need not be symmetric. Lab's A29 consumer selects skew-
symmetric matrices so one policy can be evaluated in both roles.

`reset(seed=...)` returns `MatrixObservation(role="row", remaining, step=0)`.
The strict nonnegative seed identifies a replay; native transitions consume no
randomness. `step("row", action)` stores the private commitment, returns zero
payoffs and a column observation containing only role/remaining/step. Column
observations are identical across all first actions. `step("column", action)`
terminates and emits both signed payoffs. A one-step limit truncates after the
row commitment with zero rewards. Completion at limit two terminates normally.

Masks follow the active role. Wrong-role, boolean/non-integer and out-of-range
actions fail before mutation. Before reset or after end, stepping raises.
All observations/results/configurations/snapshots are immutable. The caller must
conceal each actor's earlier private action and privileged simulator state;
the API is not process isolation against a caller with snapshot access.

Strict JSON snapshots bind the version, matrix, time limit, seed, complete
role/action prefix, current role, signed rewards and end flags. Readers reject
unknown fields and type aliases. Restoration replays the entire prefix and
checks equality before replacing state, rejecting cross-configuration input.
`complete=True` rejects unfinished prefixes and accepts termination or truncation.

This component owns no policy sampling, optimizer, opponent selection, league,
Nash solver or exploitability convention. Those belong to Lab's A29 study.
