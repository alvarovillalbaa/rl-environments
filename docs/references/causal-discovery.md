# Observation, intervention and irreducible ambiguity

Last updated: 2026-11-25

An intervention changes an equation while retaining the other mechanisms;
conditioning instead selects observations from the unchanged system. This
distinction follows [Pearl (2009), section 3.2.1](https://ftp.cs.ucla.edu/pub/stat_ser/r350.pdf).
The finite binary family below is an authored teaching and verification task.

Let U be a fair unobserved bit. Compare a chain X=U, Y=X, Z=Y with a common
cause X=U, Y=U, Z=U. Their natural joint distributions coincide: half 000 and
half 111. Setting X=0 forces 000 in the chain, but gives half 000 and half 011
under the common cause. Conditioning on X=0 would give 000 in both systems and
would therefore misrepresent the common-cause intervention.

Untried effects need not become identifiable. Compare the common cause with
Z=U, X=Z, Y=Z. Allowed interventions on X and Y alone have identical
distributions in those two mechanisms. Under held-out do(Z=0), however, the
common cause leaves X/Y marginals at 1/2 while the star sets them to zero.
A uniform two-model posterior predicts X/Y probability 1/4 (and 3/4 for
do(Z=1)); its irreducible marginal MSE is 1/16. This is an analytical reference,
not a claim that every possible model family has that floor.

The [native contract](../specs/causal-discovery-v1.md) specifies costs, visibility,
forecast scoring, RNG and episode boundaries. The environment deliberately
models shared latent causes and a known bounded hypothesis family. It does
not provide general causal identification, discovery from real observational
data, neural learning, Gymnasium adaptation or a guarantee against every
possible hidden-state leak. Lab's frozen B29 protocol (local Lab record `experiments/causal_discovery/PROTOCOL-v1.md`)
owns the separate experiment-design comparison and exact source/install proof.

## Resume the same probes under different mechanisms

In the three-node B29 example, let all three nodes share one fair
latent bit. Compare this with a model where nodes 0 and 1 copy
node 2. The two models reproduce the same natural samples from
seed 7. Their sequence is all ones, all zeros, all ones, all zeros.
The learner therefore gives the same forecast for both models.

Under the held-out intervention that forces node 2 to zero, the learner
predicts `11/32` for nodes 0 and 1. It predicts `21/32` when node 2 is
forced to one. In the shared-root model, both variables retain marginal
probability `1/2`. Each squared error is `25/1024`.
In the copying model, the truth is zero or one according to the
intervention. Each squared error is `121/1024`. The terminal reward
is the negative mean of these errors over the non-forced nodes.

A snapshot after probe three includes the selected mechanism, seed,
actions and random state. Restoring it reproduces the fourth observation.
The terminal forecast uses the configured mechanism's exact held-out
marginals and leaves the RNG state at the last probe. The simulator
packet is privileged. An agent that must choose its own next action
also needs its policy state or a replay of its public history.
[Wire contract](../specs/snapshot-json-v1.md) · Lab verification (local Lab record `docs/results/2026/11-25/causal-snapshot-transport.md`)
