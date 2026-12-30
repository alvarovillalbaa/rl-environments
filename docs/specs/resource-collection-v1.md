# Resource collection v1

`Board` configures a rectangle of width and height 2–8, a horizon of 1–16,
distinct wall cells and one to eight one-shot items. Each item has a position
and a color index of zero or one. Item order defines the bit positions in the
collected mask. Each episode starts on a caller-supplied free cell, with
the full clock and an empty mask. The seed identifies deterministic replay.

Actions 0 through 4 move east, west, south, north or wait. Every command is
available while the episode is active. Hitting an edge or wall keeps the
current position and consumes one step. Entering an uncollected item cell sets
its bit and emits that color's unit feature. Further visits emit zero. The
horizon's last transition terminates and still emits any item it collects.
This version represents the horizon as part of the task.

The immutable public observation contains position, collected mask and
remaining moves. The step returns the observed two-color feature increment.
A consumer can value the same transitions with different reward weights.
The full typed snapshot binds board, start, seed, action history and
observation. Restore replays the actions in a separate instance and checks
the reconstructed snapshot before replacing live state.

Use `snapshot_to_json(env.snapshot())` to save a reset, running or
ended snapshot. A separately configured receiver calls
`receiver.restore(snapshot_from_json(packet))`. The board must preserve
the order of its items, because changing it changes what each bit means.
Use an independent digest to select a specific packet.
[Snapshot codec](snapshot-json-v1.md) · [Worked mask and reward example](../references/theory.md#resume-one-shot-collection-from-a-saved-prefix)
