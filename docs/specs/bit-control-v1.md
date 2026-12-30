# Native bit-control/v1

Additive finite representation-learning consumer contract. Existing runtime
modules, metadata and console behavior are unchanged. No representation learner,
clustering algorithm or Q optimizer belongs in this component.

`BitConfig(start, goal, noise_bits, noise_start, horizon)` specifies two-bit
start/goal integers 0..3, 0..6 cyclic-noise bits, initial noise in its range and
1..64 allowed actions. Reset requires a strict nonnegative signed-63-bit integer
seed and deterministically restores this explicit initial configuration; the
seed is provenance, not a random draw. Instances share no state or RNG.

The public immutable observation contains `point`, `goal`, `noise`, `remaining`.
Action 0 flips point bit zero; action 1 flips bit one. Each flip rewards -1.
Action 2 collects, rewarding +10 when point equals goal or -10 otherwise, and
terminates in either case. Every action increments noise modulo 2^noise_bits.
Noise never changes core transitions, reward or end rules. Actions 0..2 are
legal while running. An unfinished last flip truncates; a last-action collection
terminates and takes precedence over truncation. Ended instances mask all actions.

Before reset or after end, stepping raises. Invalid action/configuration values,
including Boolean numbers, fail before changing state. The immutable privileged
snapshot records version, config, seed, complete action prefix, point/noise and
end flags. Restore reconstructs the entire prefix and checks exact agreement
before mutation. Successful restore returns the `BitObservation` at the saved
clock. This also applies to a cold receiver and to terminated or truncated
episodes. An ended episode's action mask stays closed. JSON readers reject
missing/extra fields, nonnative values,
actions after end and false terminal state. `complete=True` also rejects an
unfinished prefix. A snapshot is simulator evidence, not additional policy input.

The complete selected one-step state/action table is enumerable. The clock
must be retained separately by finite-horizon consumers. Any exact state
abstraction or representation-training guarantee requires its own proof;
the component supplies neither a generic MDP minimizer nor neural embeddings.
