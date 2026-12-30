# rl-environments

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Reinforcement-learning environments
<!-- project-family:end -->

Last updated: 2026-12-30

Provide reusable environments and task protocols for independent reinforcement-learning consumers.

**Status: bounded implementation, version 0.1.0.** The native
`delayed-choice/v1`, `chain/v1`, and `switch/v1` environments and their
conformance suites execute with Python's standard library. The exact local
source snapshot passed an offline wheel build, fresh isolated installation,
native/console checks and 30 installed tests. Broader environment families remain
planned.

The canonical Lab acceptance report (local Lab record `docs/results/2026/11-16/rl-installed-acceptance.md`)
and receipt (local Lab record `docs/results/2026/11-16/rl-installed-acceptance-v1.json`)
record five wheels, four fresh environments and 122 installed tests across the
four candidate components and the declared old runtime dependency. Acceptance
used explicitly staged local wheels with --no-deps under the approved storage
exception. Publication, composition pins and normal Git-URL resolution remain
outside that proof.

The additive `causal-discovery/v1` candidate provides hidden binary mechanisms,
probe/forecast actions, exact rewards and replayable snapshots. Its own
B29 acceptance (local Lab record `docs/results/2026/11-17/causal-discovery-study.md`) passed
one offline wheel, one fresh independent environment, all 50 current component
tests and the full 9,024-episode study plus source repeat. Native ledger replay
and installed byte/consumer readback passed; owned roots are removed. Earlier
receipts keep their historical module sets and scopes.

The additive [goal-grid/v1 contract](docs/specs/goal-grid-v1.md) provides
deterministic navigation, replay-validated snapshots, complete episode readers
and first-hit hindsight certificates. Its separate
A22 acceptance (local Lab record `docs/results/2026/11-17/hindsight-replay-study.md`) passed
all 60 installed component tests, the independent goal-relabel example, exact
source/repeat/installed learning equality and retained-table/update readback.
The component owns no replay-pool or training policy. Earlier runtime modules
and metadata are unchanged; all owned scratch roots are removed.

Read the [causal contract](docs/specs/causal-discovery-v1.md) and
[theory](docs/references/causal-discovery.md), or run the independent example:

```sh
PYTHONPATH=src python3.11 -B examples/causal_discovery.py
```

The additive [resource-budget/v1 contract](docs/specs/resource-budget-v1.md)
separates service reward from resource use and retains every prefix overspend,
including violations hidden by later refills. All actions remain legal while
running. Native replay and exhaustive finite kernels support independent
consumers. Its A24 acceptance (local Lab record `docs/results/2026/11-18/budget-policy-study.md`)
passed a fresh isolated 11-module wheel and all 72 component tests. Lab owns
training and any affordability guard; raw learned policies still violate budgets.
The earlier nine runtime modules, metadata and selected composition are unchanged.

The additive [solvable-maze/v1 contract](docs/specs/solvable-maze-v1.md) provides
seeded task generation with shortest native solution certificates, local-only
observations and strict prefix/JSON replay. Its
A26 acceptance (local Lab record `docs/results/2026/11-18/solvable-maze-study.md`) passes a
fresh twelve-module wheel, all 84 component tests and an independent generated
task consumer. Earlier eleven runtime modules and metadata are unchanged. Lab
owns the three teacher policies and Q learner; solvability does not guarantee
student generalization.

The additive [information-discovery/v1 contract](docs/specs/information-discovery-v1.md)
provides a hidden binary goal, informative probe, independent random screen and
strict replay. Its A27 acceptance (local Lab record `docs/results/2026/11-18/information-novelty-study.md`)
passes a fresh thirteen-module wheel, all 98 component tests, independent native
consumers and complete source/installed study execution. The earlier twelve
runtime modules and dependency-free metadata remain unchanged. Lab owns the
five known-model exploration policies and belief comparisons; this component
adds no learner or information-gain optimizer.

The additive [cooperation-signaling/v1 contract](docs/specs/cooperation-signaling-v1.md)
provides separate speaker/listener turns, private-target/public-message
observations, an explicit symbol channel and strict prefix replay. Fourteen
focused source checks and the independent example pass. A28's
separate acceptance (local Lab record `docs/results/2026/11-18/cooperation-crossplay-study.md`)
passes all 112 installed component tests, exhaustive selected prefixes and full
source/repeat/installed cross-play execution. Earlier thirteen modules, metadata
and installation receipts retain their scope. Lab owns communication learners
and partner comparisons; the component adds no partner adapter.

The additive [bit-control/v1 contract](docs/specs/bit-control-v1.md) supplies
two-bit goal control with irrelevant cyclic observations, distinct deadline/end
rules and atomic complete-prefix replay. Fourteen focused checks cover all
1,008 selected state/action edges. B30's separate acceptance (local Lab record `docs/results/2026/11-18/representation-study.md`)
passes the new sixteen-module wheel, all 140 component tests and complete native
representation/Q studies. Earlier fifteen modules, metadata and selected pins
remain unchanged. This component owns no clustering, abstraction learner or Q
optimizer; those private comparisons stay in Lab.

Run its independent example with
`PYTHONPATH=src python3.11 -B examples/representation.py`.

The additive [cue-bit/v1 contract](docs/specs/cue-bit-v1.md) wraps those unchanged
dynamics with partial or reset-only goal cues. Immutable public observations
expose the configured cue; explicit privileged observations/snapshots remain teacher
and auditor capabilities. Twenty focused source checks, all 160 installed
component tests and an independent 96-episode consumer pass. B27's
separate study (local Lab record `docs/results/2026/11-18/privileged-study.md`) compares
privileged/restricted teachers and public reactive/history imitation. Earlier
sixteen runtime modules, dependency metadata and selected pins are unchanged;
the component owns no teacher optimizer or student fitter.

The additive [reward-goal/v1 contract](docs/specs/reward-goal-v1.md) provides
hidden linear rewards, public ternary comparisons, terminal route choice and
strict atomic prefix replay. Ten focused controls and an independent 15-episode
consumer pass. B28's separate acceptance (local Lab record `docs/results/2026/11-18/goals-study.md`)
passes the new eighteen-module wheel, all 170 installed tests and complete
goal-inference/query studies. Earlier seventeen runtime modules and dependency
metadata are unchanged. Catalogue inference and comparison planning stay in Lab.

The additive [disruption-route/v1 contract](docs/specs/disruption-route-v1.md)
provides two-leg route choices with persistent hidden disruptions, public chosen
route feedback and strict atomic complete-prefix replay. Twelve focused controls
and the independent 72-episode consumer pass. B23's
separate acceptance (local Lab record `docs/results/2026/11-18/tail-risk-study.md`) passes
the new nineteen-module wheel, all 182 installed tests and complete finite
return-tail studies. Earlier eighteen runtime modules and dependency metadata
are unchanged. Probability laws, policies and risk optimization remain in Lab.

[2027 plan for the two-step evidence task and rollout replay](docs/roadmap/2027.md)

## Independent use

The [snapshot conformance checker](docs/specs/snapshot-conformance-v2.md)
tests every legal prefix within a case bound, including cold restore of
ended episodes and rejection that preserves an existing target. It checks the
type and value of each field in observations, transitions, masks and snapshots.
Run it with
`PYTHONPATH=src python3 -B -m rl_environments.snapshot_conformance --task chain`.

The [snapshot JSON codec](docs/specs/snapshot-json-v1.md) transports complete
delayed-choice, chain and switch snapshots. Its Lab replay verifies separate
producer and receiver processes in both directions between CPython 3.11 and 3.14.
The installed-wheel follow-up (local Lab record `docs/results/2026/11-19/snapshot-process-installed-study.md`)
reproduces all four pairings and passes all 199 native tests on each interpreter
from fresh offline installations of one wheel.

The codec also transports `disruption-route/v1` prefixes. The
routing replay (local Lab record `docs/results/2026/11-19/disruption-snapshot-transport-study.md`)
checks installed producers and receivers on Python 3.11 and 3.14, including
the full private mask in the packet and its public projection after restore.

Information Discovery packets preserve the seed and action prefix across
processes. A worked example follows an independent screen draw and the
posterior after two useful probes.
[Transport contract](docs/specs/snapshot-json-v1.md) · A27 replay (local Lab record `docs/results/2026/11-21/information-snapshot-transport.md`)

The additive resource-collection task exposes one-shot item features,
movement walls, a public collected mask and replayable deterministic prefixes.
Its [native JSON transport](docs/specs/resource-collection-v1.md) carries the
ordered board and collected mask into a separate receiver.
Its independent offline wheel passed 188 component tests and the complete
Lab successor-feature comparison.
[Native contract](docs/specs/resource-collection-v1.md) ·
Lab result (local Lab record `docs/results/2026/11-18/successor-features-study.md`)

The additive [matrix-game/v1 contract](docs/specs/matrix-game-v1.md) adds concealed
row/column commitments and signed zero-sum rewards. Fourteen focused source
checks and an independent pure-payoff example pass. A29's
separate acceptance (local Lab record `docs/results/2026/11-18/selfplay-league-study.md`)
passes all 126 installed tests, selected-prefix replay and complete league
execution/readbacks. Earlier fourteen modules and metadata remain unchanged;
the component owns no optimizer or exploitability metric.

Run its independent source example with
`PYTHONPATH=src python3.11 -B examples/matrix_game.py`.

From this checkout, run the source without installing dependencies:

```sh
PYTHONPATH=src python3 -B -m rl_environments conformance
PYTHONPATH=src python3 -B -m rl_environments conformance --time-limit 2
PYTHONPATH=src python3 -B -m rl_environments.finite_conformance --task chain
PYTHONPATH=src python3 -B -m rl_environments.finite_conformance --task switch
```

The declared source installation is
`python3 -m pip install .`; the console entry point is `rl-environments`.
The verified installation path used the locked offline wheel, with source
identities and commands retained in the canonical receipt.

```python
from rl_environments import DelayedChoiceEnv

env = DelayedChoiceEnv(horizon=4, success_probabilities=(0.2, 0.8))
observation = env.reset(seed=17)
root = env.snapshot()  # Privileged simulator state, not a policy input.
env.step(1)
while True:
    result = env.step(0)
    if result.terminated or result.truncated:
        break
env.restore(root)  # Replays the same random draw for a counterfactual branch.
```

The first action selects terminal success probability. Subsequent actions are
distractors. Reward is zero until a single Bernoulli draw at the horizon. A
time limit before that horizon truncates with zero reward; a limit equal to the
horizon terminates normally. Only the episode clock is visible to the policy.

Snapshots are immutable, include local random state, and restore into another
identically configured instance. They are version/configuration checked before
state changes. `oracle_value(action)` supplies an exact privileged reference;
neither snapshots nor this oracle belong in training observations.

## Deterministic finite tasks

```python
from rl_environments.finite_tasks import FiniteTaskEnv

env = FiniteTaskEnv(task="switch", time_limit=4)
observation = env.reset(seed=0)  # state="off", remaining=4
assert env.action_mask() == (True, False)
env.step(0)                     # Turns the switch on.
result = env.step(1)            # Reaches goal; reward 1 and termination.
```

`chain` advances `start -> middle -> goal` under action 1; action 0 stays at
start or returns from middle to start. `switch` toggles `off/on` under action 0;
action 1 is masked when off and reaches goal when on. Both tasks return only
`TaskObservation(state, remaining)`. Reaching goal earns reward 1 and takes
priority over truncation at the time limit. Other transitions earn zero.

These tasks accept seeds but have no randomness. Their immutable `TaskSnapshot`
records version, configuration, state, elapsed transitions and end status.
Restoration rejects inconsistent or unreachable state before mutation.

## Conformance and evidence

`run_conformance(factory, seeds=(0, 1, 17))` checks seeded resets, instance
isolation, snapshot/RNG replay, action masks and rejection, episode boundaries,
observation visibility, distractor invariance, reset-before-step behavior, and
terminal reward/oracle agreement with the declared seeded dynamics.
The factory creates fresh environments under the **delayed-choice/v1 native
contract**. This is a task-specific suite, not a general Gymnasium validator.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/adversarial -v
```

The adversarial test injects twelve known defects, including shared RNG state,
omitted RNG restoration, reward depending on a distractor, and conflated
truncation. An always-zero reward and an incorrect oracle are also rejected.
Passing finite probes does not prove all possible traces or absence
of every hidden-state leak. See [the specification](docs/specs/README.md) and
[bounded verification](docs/results/2026/11-16/delayed-choice-conformance.md).

`run_finite_conformance(factory)` in `rl_environments.finite_conformance` checks
each deterministic task against an independent transition table, including one
path to every reachable state/clock under the configured bound. Its six checks
cover reset, instance isolation, snapshot replay, masks/rejection, observation
visibility, and reward/termination/truncation semantics. The two finite tasks
add 13 unit tests and eight defect-injection subcases across both tasks. See
[finite-task verification](docs/results/2026/11-16/finite-task-conformance.md).
All historical paths leading to the same state are not exhaustively enumerated.

## Ownership

[Dynamics, counterfactual replay, and conformance](docs/references/theory.md)
explains the current native tasks, analytical expectations, and limits of the
checks. It does not establish Gymnasium compatibility or learned-policy gains.

Environment dynamics, observations, actions, rewards, termination rules,
fixtures, and task-specific validation. Lab's counterfactual-credit study is an
external consumer; study-specific policies, comparisons, and reports stay there.

Outside this component: LLM RL post-training algorithms, a general trainer, or the Open Evals scoring platform.

## Compose

Use independently, or register a pinned version in [Lab](https://github.com/alvarovillalbaa/lab). A dependency on Lab is never required. Libraries connect through declared dependencies or explicit artifact/job interfaces.

[Specification and next work](docs/specs/README.md) · [Extraction provenance](docs/provenance/lab-provenance.json)

MIT applies to the code and authored documentation in this repository. External datasets, model weights, provider services, and third-party projects retain their own terms.

[References](REFERENCES.md) · [Sources](SOURCES.md) · [Evidence limits](GAPS.md)
