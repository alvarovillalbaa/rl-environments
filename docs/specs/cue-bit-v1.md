# Cue-limited bit control v1

Native module: `rl_environments.privileged`. Version `cue-bit/v1`.
The wrapper preserves `bit-control/v1` dynamics, rewards, actions, noise,
clocks and end rules. It only changes public observations. No learner,
teacher optimizer, distillation method or generic POMDP adapter lives here.

`CueConfig(bits=0|1|2, schedule="always"|"initial")` exposes the low zero,
one or two goal bits. At reset the cue is present. Under initial scheduling,
every subsequent observation has mask0/hintNone; under always scheduling
the configured cue remains. Zero bits has mask0/hintNone at all times.
`CueObservation(point,noise,remaining,goal_mask,goal_hint)` contains no full
goal or simulator metadata. A nonzero mask carries `goal & mask`.
The public clock and physical state remain visible.

`CueBitEnv(BitConfig(...), CueConfig(...))` supplies reset, step and action
mask. Invalid actions, end priority and strict seeds retain native behavior.
Observations, results, cue configurations and snapshots are immutable.
Reset clears the episode and re-emits its cue. The wrapper owns no recurrent
student state; a consumer must clear its own memory at reset.

`privileged_observation()` and `snapshot()` deliberately expose full simulator
state for teachers and verification. They are not student policy inputs.
Pass only public observation/action/reward records to student callbacks.
This separation is an experimental input contract, not an access-control
sandbox for an agent holding the environment object.

`CueSnapshot(version,cue,native)` nests the complete original native prefix.
Restore requires matching cue and native configurations and validates before
mutating state. It returns the public `CueObservation` at the saved clock. An
initial-only cue appears when the saved action prefix is empty. An always-visible
cue retains its configured bits through termination or truncation. A history
policy that resumes after the first action must supply its own saved memory of
earlier public inputs. [Worked example](../references/theory.md#resume-with-the-policys-own-memory)

JSON parsing accepts exactly version/cue/native, strict cue
fields and the strict existing native snapshot. Complete parsing requires an
ended native episode. Parsing validates one native replay of the stored prefix;
explicit restore performs its own replay validation. Verification consumers
must account for those simulator calls separately from primary interactions.

The standalone example executes six cue profiles and native goal-control
episodes without Lab. Focused tests cover visibility, aliases, schedule/reset
boundaries, immutable records, strict arguments, end behavior and atomic replay.
Their finite cases do not certify arbitrary consumers against accidental
privileged-state access. Lab owns the B27 teacher/student comparison.
