# Test contract

`tests/adversarial/test_snapshot_conformance.py` uses T2 in-memory faults to
test cold and used snapshot targets. The fixtures cover lost first decisions,
reopened terminal and truncated states, and rejected restores that change the
target. They also verify the complete prefix bound. See the
[snapshot contract](../docs/specs/snapshot-conformance-v1.md).

`tests/unit/test_snapshot_json.py` checks byte-stable encoding, cold replay,
ended states, malformed messages, native RNG state and wrong-configuration
rejection. The Resource Collection cases check that item order fixes the
meaning of the mask, a second visit emits zero, and the last pickup can
terminate the restored episode. The [JSON contract](../docs/specs/snapshot-json-v1.md) links the
cross-process verification.

The delayed-choice native and JSON suites exercise malformed generator states
at both ends of the cursor range, including states whose only set bits are in
the low part of the first word. A failed native restore leaves the receiving
episode intact. Lab's digest-pinned rejection and credit check (local Lab record `docs/results/2026/11-20/snapshot-rng-degeneracy.md`)

`tests/unit/test_matrix_game.py` adds fourteen T1/T2 checks for pure signed
payoffs, cyclic dominance, concealed first commitments, masks, atomic invalid
actions/restores, limit priority, deterministic replay, instance isolation,
strict complete JSON and immutable records. The independent matrix example
checks all nine default pure pairs. A29's separate fresh acceptance passes all
126 component tests; Lab independently verifies all 68 selected prefixes,
151,552 sampled games and 32,768 analytic learner updates. Those scopes remain
separate from the fourteen focused native source tests.

The additive `tests/unit/test_cooperation.py` contains fourteen T1/T2 checks
for private speaker/public listener observations, role masks and atomic invalid
actions, explicit wire permutations, end/truncation priority, reset/isolation,
cross-instance prefix replay and strict complete JSON. Its independent example
solves 32 hand-coded four-symbol episodes. A28's separate installed acceptance
passes all 112 component tests; Lab verifies all 2,608 selected native prefixes,
65,536 sampled cross-play episodes and complete trained-policy updates. These
study and installation scopes remain separate from the fourteen source checks.

Last updated: 2026-11-17

Native unittest uses T2 authored in-memory environments, exact rational fixtures
and controlled local fault subclasses. No network, database, provider or shared
target is involved. Existing unit/adversarial folders retain their historical
layout. New causal dynamics, boundaries and conformance controls live in
`tests/unit/test_causal*.py`; they are pure contract checks, not live abuse tests.

```sh
PYTHONPATH=src python3.11 -B -m unittest discover -s tests/unit -p 'test_causal*.py' -v
```

Hand expectations distinguish a causal chain from common-root confounding,
validate do propagation and exact forecast error, and retain an observationally
ambiguous pair. Lifecycle tests cover held-out masks, budget/terminal priority,
seed/RNG replay, immutable visibility and atomic snapshot rejection. Conformance
controls inject conditioning, RNG omission, reward and budget defects. Component
source checks and independent installed checks must be reported separately;
older receipts do not cover newly added modules.

The additive `tests/unit/test_goal_grid.py` uses T1 hand movement, first-hit and
goal/horizon fixtures, plus T2 deterministic generated episodes. Ten tests cover
visibility, isolation, translation invariance, strict scalar types, atomic
snapshot rejection, complete-source replay, forged certificates and post-goal
suffix rejection. Its independent installed acceptance runs all 60 current
component tests; Lab separately checks Bellman termination/truncation targets,
exact native/reference DP, empty replay pools and actual saved-ledger corruption.

`tests/unit/test_budget.py` adds twelve focused T1/T2 checks for separate reward
and resource accounting, refill timing, healed prefix violations, horizon versus
truncation, observation visibility, instance isolation, strict atomic snapshots,
public-state history invariance and exhaustive kernel corruption. A24's separate
installation runs all 72 current component tests. Lab's six study checks cover
central-difference score gradients, paired inputs, exact risk integration and
saved artifacts; four additional mutations of actual main-run artifacts are
rejected by the installed reader.

`tests/unit/test_maze.py` adds twelve source tests for certified mazes: hand
movement/reward, wall collisions, goal/horizon priority, invalid configuration,
strict atomic snapshots, observation visibility, local RNG isolation, nested
wall families, independent BFS over 72 generated examples, forged certificates
and generator metadata. A26's separate fresh installation passes all 84 current
component tests. Its Lab consumer also checks all actor updates and actual saved
policies independently; those study checks do not certify other environment families.

`tests/unit/test_information.py` adds fourteen focused tests for hidden-goal
sensing and an irrelevant random screen. They cover exact conditional laws,
immutable public visibility, action/end rules, channel isolation, a deliberately
coupled-stream defect, instance/reset replay, atomic invalid actions/restores and
strict complete JSON consumption. A27's separate fresh installation passes all
98 component tests. Lab verifies every one of 2,880 conditional queries/52,140
supported outcomes and 122,880 sampled episodes with independent seed/RNG/
posterior/policy arithmetic. Ideal conditional-law proof and finite sampled
PRNG evidence remain separate; neither is a global independence proof.

`tests/unit/test_disruptions.py` and `tests/adversarial/test_disruptions.py`
add twelve T2 authored checks for two-leg routing: all 72 selected weather/action
paths, private-mask projection, persistent weather, strict parameters, atomic
invalid actions/resets/restores, complete prefixes and forged scalar/frame
payloads. B23's separate fresh installation passes all 182 component tests.
Lab independently verifies all policy outcomes, static/nested tails and frozen
sampling errors; those checks establish the finite authored scope only.
