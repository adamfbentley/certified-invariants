# Experiment 00c — ambiguity-class feasibility

Status: **BLOCKING COHERENCE FINDING**

The inherited symmetric correction grid is not a valid field-level ambiguity class when spectral positivity is enforced over every observed lattice size.

The largest symmetric bound valid on the audit grid is `U = 0.031923`. The limiting cell is `alpha=0.650, omega=2.500`.

| requested U | infeasible cells | total cells |
|---:|---:|---:|
| 0.5 | 67 | 84 |
| 1 | 76 | 84 |
| 4 | 84 | 84 |

Positive `u` requires a negative correction coefficient and is bounded by the spectral pole. The legacy inversion silently returned its boundary for unattainable requests, so nominally different positive amplitudes could represent the same model.

## Required disposition

Experiment 01 is blocked on an explicit class choice: a one-sided physically stable rational class, a much smaller symmetric rational class, or a reparameterized positive log-spectrum class. No floor or headroom ratio should be run on the inherited `U={0.5,1,4}` labels.
