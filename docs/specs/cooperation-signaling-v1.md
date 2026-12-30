# cooperation-signaling/v1

Native standard-library signaling task. `CooperationConfig` accepts strict
integer target counts 2–8, symbol counts 1–8, time limits 1/2 and an immutable
bijective symbol channel. An omitted channel becomes the identity permutation.
This task-specific interface adds explicit actor roles; it is not the older
single-actor `Environment` protocol or a general multi-agent adapter.

`reset(seed=...)` returns immutable speaker observation `(role, value, remaining,
step)`, where value is the private target and step is zero. The uniform target
uses `Random(int.from_bytes(SHA256("cooperation-signaling/v1|{seed}|target"),
"big")).randrange(targets)`. Seeds and snapshots are privileged simulator input.

`step("speaker", symbol)` emits an immutable listener observation containing
only the delivered `channel[symbol]`, remaining budget and step. It earns zero
reward. `step("listener", guess)` terminates, returning reward one exactly when
guess equals target. Terminal observations have role `terminal` and value None.
A one-step limit truncates after the send with zero reward, without a listener
turn. A completed guess at limit two terminates rather than truncates, even
when wrong. Both flags cannot be true.

Masks are role-specific and have that role's action-space length. Wrong-role,
invalid scalar and out-of-range actions fail before mutation. Stepping before
reset or after end raises. Listener observations for the same delivered message
are identical across different hidden targets; the caller must keep the earlier
speaker observation private and must not hand simulator state to an actor.
This API does not enforce a process or security boundary around privileged access.

Immutable snapshots retain version, complete configuration, seed, role/action
prefix, hidden target, active role/value, reward and end flags. Strict JSON
readers reject extra/missing fields, boolean integer aliases and non-native
array/type shapes. Restoration replays the complete prefix and checks equality
before replacing state; cross-configuration restoration is rejected atomically.
`complete=True` accepts either termination or truncation, rejecting a prefix.

The component owns no sender, receiver, optimizer, convention alignment or
cross-play evaluation. Lab's A28 consumer supplies independently trained tables
and explicitly labels privileged wire alignment. For a uniform target prior,
any one-message channel has success at most min(1, symbols/targets): each
symbol contributes at most one target's prior mass. This bound alone establishes
neither learned coordination nor success with an unfamiliar partner.
