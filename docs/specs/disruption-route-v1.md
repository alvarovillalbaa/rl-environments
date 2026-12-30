# disruption-route/v1

Two sequential route choices share one hidden three-bit disruption mask.
Bit r means route r is blocked on both legs. The explicit immutable
`DisruptionTask(payoffs, weather)` contains two legs, three routes per leg and
integer `(open, blocked)` reward pairs in [-64,64], with blocked <= open.
The mask is an integer in [0,7]. Task construction is privileged; distributions
and sampling over masks belong to the caller and are never inferred by this API.

`DisruptionEnv.reset(task)` returns a frozen public observation containing only
`payoffs`, `leg=0`, `last_route=None`, `last_blocked=None`, `terminated=False`.
`step(route)` accepts exactly integers 0..2 and returns `(observation, reward)`.
The reward is the current leg's selected route payoff under its persistent bit.
Only that route's blocked flag is revealed. After the second choice, leg=2 and
termination is true; there is no truncation or extra terminal bonus. Repeated
routes are legal and have the same blocked flag, with possibly different rewards.
Actions before reset, after termination or outside the exact domain raise
ValueError without changing state. Invalid resets preserve live state.

Snapshots are privileged immutable complete prefixes. JSON has exactly
`version`, `weather`, `payoffs`, `steps`; each step has exactly `action`,
`observation`, `reward`. The version is `disruption-route/v1`. The reader
reconstructs every step and compares complete observations with strict JSON
scalar types, rejecting omissions, reordered steps, false rewards, extra fields
and post-terminal frames. A typed restore validates the whole snapshot before
replacing live state. Initial and one-step snapshots are valid unfinished prefixes.

A dictionary snapshot uses exact JSON containers and scalar types throughout,
including the observation's nested payoff arrays. Typed restore requires
a native `DisruptionTask`, a tuple of frames, and a native
`RouteObservation` in each tuple frame. Both entry points replay the actions
and compare each supplied frame to its full native observation and reward.
For example, a JSON encoder emits the same array for `[8, -8]` and `(8, -8)`.
The dictionary input requires the list before any serialization takes place.
Rejection leaves the receiver at its existing prefix.

The API supplies no policy optimizer, CVaR routine, hidden-mask observation,
implicit probability law, external service or dependency. Lab's B23 consumer
owns the authored distributions, complete policy enumeration and sampling study.
