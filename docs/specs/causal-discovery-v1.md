# Native causal-discovery v1

Last updated: 2026-11-17

Status: local additive candidate. Import from `rl_environments.causal` and
`rl_environments.causal_conformance`. Existing delayed-choice/finite-task modules,
root imports, version and package dependencies retain their previous bytes.

`CopyModel(parents)` accepts 2..6 binary variables in an acyclic single-parent
graph. Parent `None` denotes a root copying one shared unobserved fair bit U;
other nodes copy their parent. Each probe gets a fresh U. All natural samples
are therefore all zeros or all ones. `Probe(node, value)` replaces that node's
equation and recomputes descendants; `Probe()` observes without intervention.
`evaluate(U, probe)` and `marginals(probe)` are privileged exact model APIs.
`enumerate_copy_models(n)` returns all valid assignments for n=2..4: 3, 16, 125.

## Environment

`CausalDiscoveryEnv(model, experiment_budget=4, query_nodes=None, targets=None,
query_cost=Fraction(1,100), time_limit=None)` owns local episode/RNG state.
Defaults allow probes on every node except the last; both do values on the
last node are terminal forecast targets. Explicit target nodes cannot also be
query nodes. Budgets are integers 0..64; optional time limits are 1..65.

| Operation | Contract |
| --- | --- |
| `reset(seed)` | Integer seed, immutable empty observation, fresh local RNG and full experiment budget. |
| `step(Probe())` | One natural sample, one budget unit and one RNG draw, reward `-query_cost`. |
| `step(Probe(node, bit))` | Same accounting; only a declared query node can be forced. |
| `step(Forecast(probabilities))` | One tuple of exact Fraction marginals per target, negative exact marginal MSE, terminal. The forced variable is excluded from scoring. |
| `action_mask()` | Observe; do(0,0), do(0,1), ...; forecast. Exhausted query budget leaves only forecast enabled. |
| `snapshot()` / `restore()` | Privileged version/configuration, seed, bounded actions and RNG identity. Restore independently replays actions before replacing state. |

An observation contains only the last sample/probe, experiment count, remaining
budget and transition count. It contains no mechanism, seed, RNG, prediction
label or oracle. Intermediate rewards reveal only the fixed probe cost. The
terminal score is excess Brier risk against exact effect probabilities, not
a random sampled-label Brier score. A forecast consumes no exogenous draw.
An external time limit truncates after a probe; forecasting at the same final
transition terminates normally. Invalid actions/configuration, target probes,
wrong forecast shapes and inconsistent snapshots fail before state replacement.

Public values are immutable native dataclasses. Probabilities and query costs
are explicit `fractions.Fraction` objects; floats, booleans used as integer
fields, cycles and out-of-range values reject. Snapshots are replay records,
not authenticated artifacts; Python introspection is not an access-control wall.

The [snapshot JSON codec](snapshot-json-v1.md) can carry a causal
prefix between processes. It preserves exact forecast fractions and checks
the generator state against the seed and recorded probes. Keep this
simulator packet separate from public observations and save a policy's
own belief or RNG separately when it must select new actions on resume.

## Bounded conformance

`run_causal_conformance(factory, expected_model, seeds=(0,1,17))` takes an explicit
privileged model and a fresh factory with budget 2..64 and no external time
limit. Seven checks cover independent ancestor-set dynamics/seeded draws,
observation ambiguity/visibility, instance isolation, snapshot replay, atomic
rejection, exact terminal grading and budget/masks. The policy must not receive
the checker or expected model. Time-limit priority is covered by unit fixtures.

The [independent example](../../examples/causal_discovery.py) uses no Lab import.
[Theory and limits](../references/causal-discovery.md) explains known ambiguity.
Lab owns Bayesian policies, held-out queries, study budgets and comparisons.
The earlier installed RL receipt does not establish installation of this new
candidate; its own acceptance must identify the entire selected byte set.
The later B29 result (local Lab record `docs/results/2026/11-17/causal-discovery-study.md`)
records that separate proof: 50 installed tests, full study equality, native
ledger/byte readback and completed teardown. Candidate publication remains separate.
