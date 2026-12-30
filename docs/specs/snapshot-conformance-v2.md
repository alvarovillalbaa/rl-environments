# Typed snapshot conformance

Last updated: 2026-11-19

`run_snapshot_conformance` reports `<task>/snapshot-conformance/v2` for
`delayed-choice`, `chain`, and `switch`. It uses the same bounded legal-prefix
enumeration, cold and used targets, and invalid-restore checks as
[v1](snapshot-conformance-v1.md). The checker now compares each native
record field and tuple entry by both its exact Python type and its value.
Diagnostics identify the first field with the wrong type.

For example, at the empty delayed-choice prefix, a cold restore must return an
integer `step` equal to zero. Python considers `0.0 == 0` true, so a dataclass
containing the float can compare equal to the reference. The difference is
observable in a consumer that uses `range(observation.step)`, which raises
`TypeError` for a float. The checker also distinguishes a float reward from a
boolean and a tuple of probabilities from a tuple of equal-valued booleans.

The same rule checks atomicity after a rejected restore. An unchanged numeric
value with a changed field type fails the check. For example, replacing the
stored clock `1` with `True` can cause a later native restore to reject its own
snapshot.

```sh
PYTHONPATH=src python3 -B -m rl_environments.snapshot_conformance --task delayed-choice
PYTHONPATH=src python3 -B -m unittest discover -s tests/adversarial \
  -p test_snapshot_conformance.py -v
```

This is bounded verification of native in-memory records. See the
[JSON contract](snapshot-json-v1.md) for byte transport. The
archived v1 study (local Lab record `docs/results/2026/11-19/snapshot-restore-credit-study.md`)
retains the earlier checker and its original evidence.

The Lab comparison (local Lab record `docs/results/2026/11-19/snapshot-conformance-types-study.md`)
reproduces all four type faults on the historical checker and verifies their
rejection and replay compatibility from fresh local wheel installations.
