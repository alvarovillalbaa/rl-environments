# Certified solvable mazes

Candidate native contract: solvable-maze/v1. Generated tasks use
solvable-maze-generator/v1 and configuration-bound maze-solution/v1 certificates.
All code uses the Python standard library and imports neither Lab nor trainers.

MazeConfig has odd size 3/5/7, sorted unique immutable wall coordinates, distinct
free start/goal coordinates and horizon 1–128. Configuration validation requires
a path reaching the goal within that horizon. Generated corner terminals are
opposite corners; edge terminals are noncorner boundary cells at Manhattan
distance at least size-1. A local seeded RNG chooses terminals and wall order.
Generation requires horizon at least 2*(size-1). Wall quotas are
level*(size*size//6), for levels 0–3. A wall is accepted only if a path still fits
the horizon. For fixed seed/size/mode/horizon, levels have nested wall sets and
weakly nondecreasing shortest length. The generator can undershoot the quota;
many levels tie, and level does not establish student-specific difficulty.

Every certificate binds exact configuration bytes to a shortest solution action
trace. Native replay must terminate at the goal without suffix steps; separate
BFS verifies minimal length. Generated JSON consumption additionally regenerates
the configuration from its seed/level/mode, rejecting metadata that does not
reproduce that configuration. Different seeds can legitimately produce the same
configuration; regeneration does not prove historical execution identity.
These unsigned local certificates prove finite replay properties, not execution
identity or external scientific validity.

Actions 0/1/2/3 move north/east/south/west. All four remain legal while active;
walls or bounds produce a stationary collision. A non-goal step earns -.01;
goal entry earns 1. Goal completion terminates, taking priority over equal-horizon
truncation. An unfinished horizon truncates. Reset seeds are strict integers
in [0,2**63); native movement consumes no randomness. Lifecycle masks are false
before reset and after end, including when a neighboring cell is free.

Observations expose position, goal, four local blocked directions and remaining
clock. They expose no full wall map, generator metadata or solution trace.
Immutable snapshots bind full configuration, seed, every action, final position,
accumulated reward and end flags. Restore validates complete prefix replay before
mutation. Strict JSON readers reject unknown fields, scalar aliases, unreachable
state, forged reward and actions after end. Partial snapshots are allowed;
complete-episode readers reject them.
[Shared snapshot JSON packet](snapshot-json-v1.md) · [Worked maze branch](../references/theory.md#resume-a-maze-with-the-clock-and-return-intact)

Run examples/certified_maze.py or python -m rl_environments.maze. The latter
generates and consumes 72 size/level/terminal/seed combinations. Twelve focused
tests include separate hand expectations and independently implemented BFS.
The separate A26 acceptance (local Lab record `docs/results/2026/11-18/solvable-maze-study.md`)
records the fresh twelve-module wheel and all 84 installed component tests;
it does not broaden the previous eleven-module A24 receipt. Lab owns teacher policies, Q learning,
diversity/generalization measures and any use of local blocked directions to
restrict student actions.
