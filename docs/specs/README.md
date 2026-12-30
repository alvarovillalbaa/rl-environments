# rl-environments specification

Last updated: 2026-11-18

Status: delayed-choice/v1, chain/v1 and switch/v1 source implementations and
bounded conformance checks execute. The exact local snapshot passed offline
wheel/fresh-install acceptance under a task-scoped storage exception; see
Lab's report (local Lab record `docs/results/2026/11-16/rl-installed-acceptance.md`)
and receipt (local Lab record `docs/results/2026/11-16/rl-installed-acceptance-v1.json`).
No general trainer is implemented. The later additive
[causal-discovery/v1 contract](causal-discovery-v1.md) supplies an authored binary
copy family for Lab's B29 consumer. Its separate
result and acceptance (local Lab record `docs/results/2026/11-17/causal-discovery-study.md`)
verify all 50 installed component tests and complete source/repeat/installed
execution. Earlier receipts retain their exact earlier snapshots. Other
environment families and general adapters remain planned.

The later additive [goal-grid/v1 contract](goal-grid-v1.md) supplies five-action
navigation, strict complete-episode readers and source-bound first-hit relabel
certificates for Lab's A22 consumer. Its
separate acceptance (local Lab record `docs/results/2026/11-17/hindsight-replay-study.md`)
passes 60 installed component tests, complete source/repeat/installed equality,
actual learned-table/update replay and owned cleanup. Earlier eight runtime
modules and dependency-free metadata remain unchanged.

The additive [information-discovery/v1 contract](information-discovery-v1.md)
defines hidden-goal/probe/random-screen outcomes, exact conditional laws,
separate random channels and strict prefix replay. Its
A27 acceptance (local Lab record `docs/results/2026/11-18/information-novelty-study.md`)
passes all 98 installed component tests and complete known-model study/consumer
readback. Earlier source modules and selected pins retain their exact scope.

The additive [bit-control/v1 contract](bit-control-v1.md) defines explicit
two-bit point/goal control, irrelevant cyclic noise, clocks, masks and strict
atomic native prefix replay. Its B30 acceptance (local Lab record `docs/results/2026/11-18/representation-study.md`)
passes all 140 installed component tests, exhaustive selected native edges and
complete source/repeat/installed representation studies. It adds no generic
state minimizer, learned encoder or trainer. Earlier fifteen runtime modules
and dependency-free metadata remain unchanged.

The additive [cue-bit/v1 contract](cue-bit-v1.md) provides partial, persistent
or reset-only goal cues over unchanged bit-control dynamics. Public observations
and privileged snapshots have separate explicit types; strict cue/native replay
is atomic. Twenty focused native checks, all 160 installed component tests and
the independent consumer pass in B27's separate acceptance (local Lab record `docs/results/2026/11-18/privileged-study.md`).
Earlier sixteen runtime modules and dependency metadata are unchanged. Teacher
policy search, public-history imitation and information ceilings belong to Lab.

The additive [reward-goal/v1 contract](reward-goal-v1.md) defines hidden
two-feature linear rewards, deterministic expert ties, public comparisons,
terminal deployment and strict atomic complete-prefix replay. Ten focused
controls, the independent consumer and all 170 installed tests pass in
B28's separate acceptance (local Lab record `docs/results/2026/11-18/goals-study.md`).
Earlier seventeen modules and metadata remain unchanged; posterior inference,
query selection and return contingency planning belong to Lab.

The additive [disruption-route/v1 contract](disruption-route-v1.md) defines
two-leg routing with a persistent private weather mask, public selected-route
feedback and strict atomic prefix replay. Twelve focused controls, the independent
72-episode example and all 182 installed tests pass in B23's
separate acceptance (local Lab record `docs/results/2026/11-18/tail-risk-study.md`).
The component supplies no implicit distribution or risk optimizer; Lab owns
those experiments. Earlier eighteen runtime modules and metadata remain unchanged.

## Responsibility

The resource-collection contract exposes a fixed clock, movement and item
features. Reward weighting and the successor-feature experiment belong to
the consumer. Its local wheel and installed study passed.
[Resource collection v1](resource-collection-v1.md) ·
Verification (local Lab record `docs/results/2026/11-18/successor-features-study.md`)

The additive [matrix-game/v1 contract](matrix-game-v1.md) defines concealed
commitments, signed zero-sum payoffs, role masks, truncation and complete replay.
Fourteen source checks pass. A29's
separate acceptance (local Lab record `docs/results/2026/11-18/selfplay-league-study.md`)
passes 126 installed tests, all 68 selected prefixes and complete league
readbacks. It adds no general multi-agent adapter, optimizer or Nash solver.

The additive [cooperation-signaling/v1 contract](cooperation-signaling-v1.md)
defines explicit role turns, private/public observations, symbol permutations,
termination/truncation and strict replay. Fourteen focused source checks pass;
the separate A28 acceptance (local Lab record `docs/results/2026/11-18/cooperation-crossplay-study.md`)
passes all 112 installed tests and complete source/repeat/installed cross-play
readbacks. It is not an adapter for the existing single-actor protocol, and
adds no learner. Earlier thirteen runtime modules and metadata are unchanged.

The additive [solvable-maze/v1 specification](solvable-maze-v1.md) defines
seeded feasible task generation, configuration-bound shortest solution traces,
local observations and native complete-prefix replay. Its separate
A26 acceptance (local Lab record `docs/results/2026/11-18/solvable-maze-study.md`)
covers all 84 current installed component tests and independent consumers.
Earlier evidence retains its exact source sets.

Environment dynamics, observations, actions, rewards, termination rules, fixtures, and task-specific validation.

## First next work

- [x] Specify three environments with explicit state, action, reward, and termination semantics.
- [x] Choose its native public interface from Lab's counterfactual branching study.
- [x] Version the environment and keep simulator/oracle state outside observations.
- [x] Validate the locked offline wheel and a fresh independent installation under the approved task exception.
- [ ] Add adapters or additional environment families only against an actual consumer.

## Interfaces and composition

`rl_environments.Environment` declares the native contract:

| Operation | Contract |
| --- | --- |
| `reset(seed: int)` | Returns immutable `Observation(step=0, remaining=horizon)`; resets local RNG and all episode state. |
| `step(action: int)` | Accepts exactly integers 0/1 and returns immutable `StepResult`. Invalid inputs preserve state; stepping before reset/after end raises. |
| `action_mask()` | Both actions enabled during an episode, both disabled before reset/after end. |
| `snapshot()` | Privileged immutable `Snapshot` contains version, configuration, clock, initial choice, end state and local RNG state. |
| `restore(snapshot)` | Restores a matching version/configuration atomically, including RNG; rejects inconsistent payloads. |
| `oracle_value(action)` | Exact full-episode expected return for the initial action; zero if the configured limit prevents completion. |

`DelayedChoiceEnv(horizon=4, success_probabilities=(0.2, 0.8), time_limit=None)`
uses first-action-dependent terminal success and action-independent distractor
steps. Only one random draw is consumed, at termination. Observations contain
the clock only, so snapshots/oracle state must remain outside policy input.

Lab owns training/evaluation seed separation and study protocols. This component
does not quietly allocate held-out seeds or mix simulator state into training
records. The package has zero runtime dependencies and never imports Lab,
contacts providers, or assumes a sibling checkout.

## Finite-task contract

`rl_environments.finite_tasks.FiniteTaskEnv(task="chain" | "switch", time_limit=4)`
is the native finite-state consumer interface for Lab's measured reward-fault
study. It retains reset, step, action mask, snapshot and restore operations,
with distinct immutable `TaskObservation`, `TaskStepResult` and `TaskSnapshot`
types. The task and positive integer time limit are explicit configuration.

| Task | State/action rule | Reward/end rule |
| --- | --- | --- |
| chain/v1 | Action 1 advances start -> middle -> goal. Action 0 keeps/returns to start. Both actions are legal before end. | Goal gives reward 1 and termination. |
| switch/v1 | Action 0 toggles off/on. Action 1 is masked when off and reaches goal when on. | Goal gives reward 1 and termination. |

Nonterminal transitions earn zero. The time limit truncates an unfinished task;
reaching goal on the final transition terminates normally. Ended instances mask
both actions. Invalid or masked actions fail before writing state. Observations
expose state and remaining budget, with no separate hidden task variables.

Deterministic task reset accepts an integer seed but consumes no RNG. Snapshots
include full version/configuration, state, elapsed transitions and end status.
Restore validates clock ranges, state reachability and end consistency atomically.
The conformance suite probes each reachable state/clock through one canonical
path against an independent table; it does not certify arbitrary hidden history.
The finite modules are additive and leave the initial delayed-choice source
snapshot unchanged. Consumers must select the complete source file set in their
own locks; the extended package is a different byte set from the earlier export.

## Acceptance

The additive [resource-budget/v1 specification](resource-budget-v1.md) defines
observable overspending, refill timing, strict complete-prefix replay and finite
resource kernels. Its separate A24 acceptance (local Lab record `docs/results/2026/11-18/budget-policy-study.md`)
covers all 72 current installed component tests and independent kernel/example
consumers. Earlier receipts below retain their original source sets.

The source runs independently, declares dependencies, includes a useful example
and focused checks. The staged local wheel also passed fresh isolated native/CLI
checks and 30 installed tests. The cross-component receipt records five wheels,
four environments and 122 tests; it does not establish publication, composition
pin changes or normal Git-URL dependency resolution. Native finite probes do not prove
arbitrary environment correctness, vectorization, multiprocessing safety,
Gymnasium compatibility, or learned-policy improvements.
