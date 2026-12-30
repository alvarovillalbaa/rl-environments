# reward-goal/v1

This additive finite contract exposes three public routes with two integer
features in [0,4]. A private reward goal has two nonnegative integer weights
in [0,3], excluding (0,0). Deployment chooses one route, receives its feature
dot product with the goal and terminates. A privileged deterministic expert
demonstrates the first maximum-reward route. Positive scalar multiples can be
indistinguishable under all comparisons and demonstrations.

Before deployment, an agent may compare distinct feature vectors. Each query
uses one of 0..120 allowed comparisons and returns -1/0/+1 according to the
hidden reward difference. Query reward is zero. Query allowance is a count,
not a monetary or reward penalty. Deployment is always legal before termination,
including at zero allowance. No actions are legal after termination.

Public immutable observations contain only routes, remaining query allowance,
the last comparison answer and termination. Reset clears all answers and prefix
state. Native objects, goals and snapshots are explicit teacher/auditor
capabilities rather than an access-control sandbox. Inference algorithms and
query selection belong to consumers, not this component.

Snapshots retain version, private goal, layout, original allowance and complete
typed action/observation/reward prefix. JSON records have exact keys and types;
replay validates every frame and reward. Restore validates the candidate before
changing the live object. Earlier runtime modules and dependency metadata stay
unchanged. This is a finite linear-reward environment, with no claim of arbitrary
inverse reinforcement learning, stochastic teachers or nonlinear rewards.
