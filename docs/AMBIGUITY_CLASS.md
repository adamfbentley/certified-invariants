# Ambiguity-class disposition

Status: Stage-0 design decision, 2026-07-11.

## Rejected inherited class

The inherited field spectrum is

```text
S(k) = A k^(-(1+2 alpha)) / (1 + rho k^omega).
```

Its width-amplitude coordinate `u` is not a free symmetric parameter.
Positive `u` requires `rho < 0`; spectral positivity then imposes a pole
boundary determined by the largest observed wavenumber. Experiment 00c found
that the requested `U={0.5,1,4}` grid contains widespread infeasible cells.
The old numerical inversion silently returned the boundary when the request
was unattainable, causing distinct nominal amplitudes to represent the same
model. This invalidates that grid as a declared ambiguity set.

The rational family remains useful as a provenance comparator and as a
one-sided physically stable family when `rho >= 0`. It is not used for the
new symmetric minimax experiments.

## Adopted candidate class

The Stage-1 candidate is

```text
log S(k) = a0 - (1 + 2 alpha) log k + b (k/k_ref)^omega,
k_ref = max observed k,
omega in [0.3, 2.5], b in [-B, B].
```

Properties:

1. The spectrum is positive for every finite `b`.
2. Both coefficient signs are allowed without a pole.
3. The correction vanishes as `k -> 0` for every `omega > 0`, matching an
   infrared-irrelevant perturbation.
4. `B` has a direct interpretation: maximum absolute log-spectral distortion
   on the observed band. It does not pretend to be a width correction of the
   same magnitude at every `omega`.
5. At fixed `omega`, `b` is an additive log-spectrum action. Bounded classes
   are still not group orbits, so no Hunt-Stein claim follows.
6. At `b=0`, `omega` is unidentified. Every local calculation fixes `omega`
   per cell; no joint regular Fisher calculation is quoted at that boundary.

## Declared experimental bounds

Experiment 01a audits `B={0,0.1,0.25,0.5,1}`. These correspond to maximum
pointwise spectral factors from `exp(-B)` to `exp(B)`. Larger values are
stress tests and must be labeled as such. The initial Stage-1 training grid
should use `B<=0.5`; `B=1` is retained as a robustness stress cell.

The target interval remains `alpha in [0.35,0.65]`, the log-amplitude bound is
`|a0| <= log(10)`, and every least-favourable pair must keep both alpha
endpoints inside the target interval.
