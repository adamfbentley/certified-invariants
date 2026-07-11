# Estimands and certificates

Status: binding Stage-0 coherence specification. This document defines the
objects that code and reports may call a ceiling, certificate, Bayes risk, or
minimax floor. It implements ROADMAP Stage 0.7 and prevents those ledgers from
being merged without a theorem.

## 1. Model chart

The clean spectral model is

```text
S(k) = exp(a0) k^(-(1+2 alpha)) / (1 + rho k^omega),
a0 = log(D/nu), rho = nu2/nu, omega > 0.
```

This is algebraically identical to the legacy simulator. It removes the
non-identifiable split between `D` and `nu` and makes the infrared-irrelevant
sign `k^(+omega)` explicit. The declared coordinate chart is
`(alpha, a0, rho, omega)`. Its alpha derivative holds the other three
coordinates fixed and is exactly `-2 log k`.

The legacy fixed-`z+omega` alpha direction remains available only under the
explicit name `fixed_absolute_correction_exponent`. Naive `I_alpha,alpha`
depends on this chart. Effective information does not change when the target
score is shifted by a nuisance-score direction, provided the nuisance tangent
space is regular and unchanged.

At `rho = 0`, `omega` is unidentified. Code must either fix `omega`, define a
nonregular boundary experiment, or stop. The default information API stops.

## 2. Local information ledger

For full-data score vector `s(X)` and deterministic representation `T=f(X)`,

```text
s_T(T) = E[s(X) | T]
I_T    = E[s_T(T) s_T(T)^T].
```

With target alpha and nuisance block eta, the effective information is the
Schur complement

```text
I_eff,T = I_T[alpha,alpha]
          - I_T[alpha,eta] inv(I_T[eta,eta]) I_T[eta,alpha].
```

The local information fraction is

```text
q_T(theta) = I_eff,T(theta) / I_eff,X(theta).
```

In population, `0 <= q_T <= 1`. Values above one are leakage, estimation
bias, an incorrect score, or a chart mismatch; they are never clipped.

Conditional scores are estimated out of sample. The primary estimator must be
cross-fitted. Reports include regression class, folds, training sample size,
evaluation sample size, estimator seeds, and uncertainty. Prediction-squared,
cross-moment, and variational estimates are distinct:

- `E[g g^T]` is simple but has positive bias when a fitted null is noisy.
- `E[g s^T]` is null-unbiased with held-out predictions but can be indefinite
  in finite samples.
- `E[g s^T + s g^T - g g^T]` is a population lower bound on induced Fisher
  information for any fitted `g`; finite-sample uncertainty remains required.

## 3. Bayes-risk ledger

For a declared prior `pi(alpha, eta)` and loss `ell`,

```text
R_Bayes(delta) = E_pi E_theta[ell(delta(X), alpha)].
```

Prior-averaged RMSE belongs only in this ledger. Its references are the Bayes
rule/posterior mean under squared loss and the Bayes risk. A local quantity
such as `1/sqrt(I(theta0))` is not its exact denominator.

## 4. Minimax-risk ledger

For a closed declared parameter set `Theta`,

```text
R_max(delta) = sup_(alpha,eta in Theta) E[ell(delta(X), alpha)].
R_star       = inf_delta R_max(delta).
```

Training may optimize a numerical approximation, but final evaluation uses an
independent adversary and reports optimization bounds or unresolved gaps.
Every endpoint of a Le Cam pair must remain in `Theta`. A separation
`Delta alpha` is not itself an RMSE floor: reports state the precise theorem,
loss, divergence convention, and constants used to convert indistinguishability
into a risk lower bound.

## 5. Representation protocol

Architectures are factored as `X -> f_phi(X)=Z -> g_psi(Z)=alpha_hat`.
Certification freezes `f_phi` and estimates the information in `Z` with a new,
held-out conditional-score fit. Predictor RMSE evaluates the complete
estimator and cannot substitute for representation information.

Global sufficiency and local efficiency are not synonyms. The periodogram is
sufficient for the full Gaussian spectral family. The efficient score is a
local target at a specified parameter point. Claims across a parameter region
must report a grid or uniform bound rather than extrapolating from one point.
