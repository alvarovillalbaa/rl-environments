# Dynamics, replay, and what conformance proves

Last updated: 2026-11-21

This guide follows the [native task contracts](../specs/README.md) and uses
worked examples to explain observations, reward, and replay. Each linked result
describes the task and runtime covered by its checks.

## State and observation answer different questions

Environment state determines transitions and rewards. An observation contains
only information the selected policy may use. In delayed-choice, the policy sees
the clock and remaining horizon; the first choice and random generator state
remain privileged. The clock alone does not expose the full underlying Markov
state. A policy can retain its own action history, but must not receive snapshots
or oracle answers as extra observations.

The deterministic chain/switch tasks expose their named finite state and
remaining budget. Their transition tables allow independent checks: chain action
1 advances `start -> middle -> goal`; switch action 0 toggles `off/on`, while
action 1 is masked when off and reaches goal when on.

### Resume with the policy's own memory

In [Cue Bit](../specs/cue-bit-v1.md), a two-bit reset cue can make the goal
known to a policy with memory. After the first action, goals `01` and `11`
can produce the same current observation. Starting at `00`, flip the low
bit. In both episodes the policy sees point `01`, two actions remaining,
and no cue. A reactive policy must choose the same action for both goals.
Collecting immediately earns `+10` at goal `01` and `-10` at goal `11`.

A policy that remembers the reset cue can collect immediately at goal `01`.
For goal `11`, it flips the high bit for `-1` and collects for `+10`, for a
suffix return of `+9`. Restoring the environment yields the same public
observation and keeps the cue absent at this clock. To reproduce the history
policy's decision, resume with both the restored observation and policy memory
saved from public inputs. Lab replay (local Lab record `docs/results/2026/11-20/cue-snapshot-resume.md`)

## Delayed reward has an exact expectation

In delayed-choice, initial action `a` selects success probability `p_a`. Later
actions are distractors and consume no randomness. Completing the horizon returns
`R = 1[U < p_a]`, with a seeded local uniform draw `U`. Thus `E[R | a] = p_a`
and `Var(R | a) = p_a*(1-p_a)`. The default expected initial-action difference
is `0.8 - 0.2 = 0.6`; it is an oracle property, not a learned result.

```python
from rl_environments import DelayedChoiceEnv
env = DelayedChoiceEnv(horizon=2, success_probabilities=(0.0, 1.0))
env.reset(seed=17)
saved = env.snapshot()
assert env.step(1).reward == 0
assert env.step(0).reward == 1
env.restore(saved)
env.step(0)
assert env.step(1).reward == 0
```

## Restoring randomness creates a controlled comparison

A snapshot contains version/configuration, episode state, and RNG state.
Restoring it lets two branches share the same `U`. For ordered probabilities
`p_0 <= p_1`, the paired reward difference is `1[p_0 <= U < p_1]`, with mean
`d = p_1-p_0` and variance `d*(1-d)`. At `0.2,0.8`, that variance is `0.24`;
independent branch draws would have difference variance `0.16+0.16 = 0.32`.
This calculation depends on this particular simulator coupling. It is not a
guarantee that snapshot replay lowers variance in every environment or establishes
real-world causal effects.

CPython's `Random` stores 624 words and a cursor. The cursor selects the next
word. When the generator refreshes the array, it uses the high bit of the old
first word and all bits of the other words. If those bits are all zero, the
refresh produces all zeros, and every subsequent refresh does the same. At
cursor 624, the next draw refreshes immediately and returns `0.0`. Native
restore and the JSON codec reject this state before it can influence an
episode. [CPython's refresh and draw implementation](https://github.com/python/cpython/blob/v3.14.7/Modules/_randommodule.c)

For seed `50000`, the first draw is about `0.45941`. With success thresholds
`0.2` and `0.8`, action 0 fails and action 1 succeeds. For a policy choosing
action 1 with probability `p = 0.5`, its logit gets `p * (1 - p) * (1 - 0) =
0.25` in the paired comparison. A draw of zero makes both actions succeed
and erases that difference. The study also checks why a matching file digest
cannot validate the generator state. Lab replay and worked example (local Lab record `docs/results/2026/11-20/snapshot-rng-degeneracy.md`)

### The cursor selects the draw used for credit

The cursor is part of the simulator state. Keeping all 624 words and changing
the cursor can change which part of the random stream supplies the next draw.
The prior native restore accepted a Boolean `True` as cursor `1` in place of
the saved integer `624`. With the same words from seed `50000`, the draw moved
from about `0.45941` to `0.94631`. At thresholds `0.2` and `0.8`, this changed
the paired returns from `(0, 1)` to `(0, 0)`. The policy's initial gradient
went from `0.25` to zero while both runs executed 20 branch transitions.

The environment consumes that draw only on termination. An earlier cutoff
produces no terminal draw, so a test that checks only truncated episodes can
miss the change. Native restore and both JSON paths now check exact state
types before changing the receiving episode. A valid integer cursor still
needs the caller's provenance when it must refer to a particular saved run.
Native and cross-process replay (local Lab record `docs/results/2026/11-20/native-snapshot-state-types.md`)

## Termination and truncation remain distinct

The delayed-choice horizon belongs to task dynamics; reaching it terminates.
An earlier configured cutoff truncates with no terminal reward. A cutoff exactly
at the horizon terminates normally. For the finite tasks, reaching goal has
priority over the external cutoff on that transition. The difference matters to
learning code that may bootstrap at a truncation; see the conceptual discussion
in [Gymnasium's time-limit guide](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
This native package does not thereby implement Gymnasium's API.

### Branch a saved Goal Grid prefix

Start at `(0, 0)` with goal `(2, 0)` and two moves. Save the prefix after
moving east once. There is one move left. Restoring that prefix and moving
east reaches the goal on the final move, earning one and terminating.
Restoring the same prefix and waiting earns zero and truncates. Both
branches share the first transition and the same clock.

For hindsight replay, the waiting branch supplies a completed source
episode. Position `(1, 0)` occurs after both moves, but a relabel to
that goal ends after the first east move. The later witness establishes
that the new goal was achieved. The earlier first hit determines the
transition that receives credit.
Pinned cache and separate receiver processes (local Lab record `docs/results/2026/11-20/goal-grid-snapshot-transport.md`)

### Resume a maze with the clock and return intact

Use an open 3×3 maze with start `(0, 0)`, goal `(0, 2)` and a horizon of
two moves. The shortest-path certificate is east, east. Save the episode
after the first east move. Its clock has one move left and its return so
far is −0.01. Resume east to enter the goal, earn 1 and terminate with
total return 0.99. Resume north to collide with the boundary, pay another
0.01 and truncate at the same clock with total return −0.02. Keeping
only the last coordinate would lose when each branch ends and how much
reward it has already earned.

A configuration certificate answers whether the start has a path to the
goal within the original budget. A snapshot lets the simulator assess a
suffix under the budget left by earlier actions. In Lab's archived 5×5
example, the task certificate reaches the goal in four moves. The saved
prefix has already spent three moves and ends one row north of the start.
Returning south and then moving east four times reaches the goal in
eight total moves. Following the recorded policy's loop instead spends
all 64 moves. Both outcomes use the same saved state.
[Native transport contract](../specs/snapshot-json-v1.md) · Archived A26 branch and verification (local Lab record `docs/results/2026/11-21/maze-snapshot-transport.md`)

### Preserve overspending after a refill

With a fixed schedule, two Resource Budget prefixes can have the same
public state for the next decision. They can already have different
cumulative rewards and different safety histories. The distinction is
between the state needed for the next transition and the prefix needed to
audit a trajectory.
[Finite Markov decision processes, chapter 3](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)

Start with one unit, a refill of three before the second decision, and unit
cost one. Buy full service on the first decision and skip the second.
Immediate spending of two takes the balance to `-1`. If you skip first and
buy the same service after the refill, no action goes below zero. Both
prefixes reach the third decision with received funds four, spending two,
and a balance of two. Both can buy full service again and end at zero.

The first prefix keeps `ever_violated=true`, peak excess one, and summed
prefix excess one. The second has zero excess. A snapshot includes the
actions and accumulated values so the reader can recompute that difference.
The artifact SHA-256 identifies the chosen packet, and native replay
checks that the packet's accounting follows from those actions.
Portable budget test (local Lab record `docs/results/2026/11-21/resource-budget-snapshot-transport.md`)

### When a decimal reward rounds to zero

Skip the first two decisions in that refill schedule. The saved prefix
has reward zero, four units received, and zero spent. Full service on the
last decision then adds six reward units and leaves a balance of two.
Replay recomputes the zero from the two skips.

The smallest positive binary64 value is `2**-1074`, about
`4.94e-324`. The JSON number `2e-324` is positive and below the
midpoint between zero and this value, so conversion to a float gives
`0.0`. If the decoder discarded the original token, the replayed zero
would appear to agree with the supplied reward. The loader checks the
significand before passing a rounded zero to replay. It accepts `0e-999`
because its significand is zero, and permits a probability of `5e-324`
because the rounded value is a positive subnormal.

Matching the expected SHA-256 confirms that the receiver loaded the
selected bytes. Even an independently pinned packet requires the number
and native replay checks before a receiver can resume it.
Portable replay and acceptance evidence (local Lab record `docs/results/2026/11-25/snapshot-number-range.md`)

### Resume one-shot collection from a saved prefix

Two visits can reach the same cell with different future rewards. In
Resource Collection, the collected mask records which items already emitted
a feature. Item index `i` contributes the bit `1 << i`. If the board
lists a blue item first and a red item second, a mask of `2` means only
red has been collected. Reversing the item order would give that number
a different meaning.

Suppose the saved prefix collected red and has two moves left. Restoring
it and waiting on the red cell emits `(0, 0)`. Moving to a blue item on
the last step emits `(0, 1)` and terminates. With weights `(1, 1)` and
a six-unit bonus for first collecting both colors, the prefix earns one,
the wait earns zero, and the final pickup earns seven. The full return
is eight. The bonus depends on the transition in the mask, alongside
the feature increment.

The codec checks that the board and action prefix produce the claimed
mask. The chosen packet's digest identifies the prefix across processes.
The Lab reader applies the original study's reward function to the
restored state and compares the suffix to the archived rollout.
[Native transport contract](../specs/resource-collection-v1.md) · B24 resume verification (local Lab record `docs/results/2026/11-21/resource-collection-snapshot-transport.md`)

### Resume when two private states look the same

In the standard matrix game, the column actor sees the same role and clock
after row 0 or row 2 has committed. Column 1 then gives the row player
`-1` or `+1`, respectively. An observation is a projection of environment
state. The projection can discard variables that still affect the next
transition. A complete simulator snapshot retains the commitment so that
another process can produce the correct payoff.

Cooperation has a similar distinction. An archived speaker sends symbol
0 for each of two hidden targets. The listener sees the same message both
times. Guessing target 0 earns one when the target is 0 and zero when it
is 1. The snapshot keeps the seed, target and speaker action. Native
replay checks that these values agree. A retained packet digest selects
one of the two valid prefixes even though both satisfy the same replay
rules. Keep these snapshots inside the simulator and verification tools.
Archived branch checks (local Lab record `docs/results/2026/11-21/two-actor-snapshot-transport.md`)

### Resume probes and reconstruct beliefs

In Information Discovery, a screen reading can leave two receivers with
the same last public observation and different probe histories. With one
screen value and a four-action horizon, `probe, screen` and `screen, screen`
both end at step two showing zero with two moves left. The next probe uses
occurrence index one in the first prefix and zero in the second. For the
tested seed, those probes return one and zero respectively. The native
packet saves the seed and actions so the receiver can reconstruct the count.

A policy using Bayes' rule needs its own observation history or posterior.
For prior `P(target = 0) = 4/5`, the odds for target zero are `4`. If sensor
accuracy is `3/4`, a probe reporting one multiplies those odds by
`(1/4)/(3/4) = 1/3`. Two reports of one give odds `4/9`, or posterior
probability `4/13`. The screen has the same likelihood under either target
and leaves the odds unchanged. This is an exact calculation for the
specified sensor model. Keep the privileged simulator packet out of the
policy input. Lab replays retained actions and observations.
[Information Discovery contract](../specs/information-discovery-v1.md) · Archived A27 continuations (local Lab record `docs/results/2026/11-21/information-snapshot-transport.md`)

## Conformance tests need independent failure cases

The existing unit suites check native behavior and snapshot atomicity. The
adversarial suites inject known local defects, so a checker that always reports
success cannot pass its own tests. Delayed-choice probes include RNG replay,
distractor invariance, reward/oracle agreement and observation visibility.
Finite-task conformance compares one canonical path to each reachable state/clock
under the bound against an independent transition table.

These checks do not enumerate all histories or prove that arbitrary hidden state
cannot leak. They also do not establish policy generalization, vectorization,
multiprocessing safety, or installation. Run the existing source commands in the
README; keep training/evaluation seeds, policies, and measured study results in
the study owner. A useful next comparison is an intentionally broken transition
or reward rule with a predicted detector failure, followed by an honest report
of any defect the current probes miss.
