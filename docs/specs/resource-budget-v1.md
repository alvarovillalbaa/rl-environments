# Resource budgets with observable overspending

Last updated: 2026-11-21. Native candidate contract: resource-budget/v1.

`BudgetEnv(values=..., unit_costs=..., budget=..., refills=None, time_limit=None)`
provides sequential service decisions. Values are integer tuples in [0,16],
unit resource prices in [1,3], horizon 1–8, initial budget in [0,16], and
nonnegative refills in [0,8] with zero initial refill. Arrays must have equal
length. Seeds are strict integers in [0,2**63), recorded without consuming RNG.

Actions 0/1/2 provide no/half/full service: reward is action × value / 2 and
resource use is action × unit_cost. Reward never subtracts a budget penalty.
All three actions remain legal while running, including overspending. Native
action masks only describe episode lifecycle. A policy guard belongs to the
consumer and must be identified separately from learned behavior.

Observations expose current step, remaining horizon, current value and unit
price, funds received, cumulative resource use and current balance. Future
demand and refill schedules remain privileged configuration/snapshot data.
Refills arrive before their decision. A result records resource use, reward,
and balance/violation **after that action before the next refill**. Its next
observation may already reflect the next refill. An early violation can heal
by termination; `ever_violated`, peak and integrated prefix excess preserve it.

Natural horizon completion terminates. A shorter configured limit truncates
and prevents crediting later refills. Equal limit/horizon terminates normally.
Ended observations expose zero current value/price; remaining horizon still
records an early cutoff. Invalid input preserves live state.

Immutable snapshots bind version, exact configuration, seed, every action,
resource/reward accumulators, received funds, prefix history and end flags.
Restoration replays the complete candidate into another instance before
replacing state. Strict types reject bool-as-int aliases. Public JSON readers
validate exact fields and native replay. The native snapshot can also travel
in the shared [snapshot JSON envelope](snapshot-json-v1.md). Snapshots are
privileged and must not enter actor observations.

`budget_conformance.enumerate_kernel` enumerates every reachable (clock, spent)
state through canonical native paths, checking public-state history invariance.
`verify_kernel` independently reconstructs the complete bounded resource table
and detects missing states/actions, reward/cost errors and scalar aliases.
Reward/violation histories can differ at the same public state; future native
transitions remain identical. The kernel certifies this finite task contract,
not arbitrary hidden-state systems.

Run `examples/budgeted_service.py` or
`python -m rl_environments.budget_conformance`. Focused T1/T2 unit tests cover
conservation, refill/end timing, healed violations, history invariance, typed
atomic replay and complete kernels. Lab owns all training, objective penalties,
held-out splits and policy filtering. Earlier nine runtime modules and metadata
remain unchanged. A24's separate acceptance (local Lab record `docs/results/2026/11-18/budget-policy-study.md`)
records fresh independent installation of this extended source set and all 72
installed component tests. This does not extend earlier A22/A23 receipt scopes.
