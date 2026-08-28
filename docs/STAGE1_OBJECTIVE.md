# Stage-1 objective and training protocol

**Historical freeze note (2026-08-28):** Experiment 01 pivoted 2026-07-11; the Experiment-01 training freeze below is historical.

Status: implementation specification. No Stage-1 model training begins until
the remaining Experiment-01 summary-likelihood validation is dispositioned.

## 1. Statistical experiment

The primary robust benchmark uses

```text
log S(k) = a0 - (1 + 2 alpha) log k + b (k/k_ref)^omega
```

with `alpha in [0.35,0.65]`, `|a0| <= log(10)`, fixed-omega task cells in
`{0.3,0.5,1.0,1.5,2.5}`, and `|b| <= B`. The primary training bounds are
`B={0,0.1,0.25,0.5}`; `B=1` is a labeled stress test. Fixing omega per task
cell avoids treating the unidentified `omega` coordinate as regular at
`b=0`. A later mixed-omega experiment is a separate nonregular task.

Each observation is one independent field at every size in
`{32,48,64,96,128,192,256}`. Training, validation, conditional-score
certification, and worst-cell testing use disjoint RNG seeds.

## 2. Representation/estimator split

Every learned system is factored as

```text
fields X -> encoder f_phi -> representation Z -> head g_psi -> alpha_hat.
```

The inherited scalar-output CNN is retained as an estimator baseline. New
representation claims require a declared bottleneck dimension and certify
the frozen `Z` with a newly fitted, cross-fitted conditional-score model. Head
RMSE cannot substitute for information in `Z`.

Primary bottleneck dimensions: `dim(Z) in {1,3,8}`. Dimension one tests the
efficient-score hypothesis; dimension three can represent target plus two
regular nuisance coordinates; dimension eight is a redundancy control.

## 3. Three non-interchangeable objectives

### Benign

`b=0`, omega fixed, nuisance `a0`. Minimize mean squared alpha error. This is
the optimizer/architecture check and must recover the known pure-power score
shape before robust training proceeds.

### Bayes

Minimize prior-integrated MSE under the declared product prior

```text
alpha ~ Uniform[0.35,0.65]
a0    ~ Uniform[-log(10),log(10)]
b     ~ Uniform[-B,B]
```

at fixed omega. Results belong to the Bayes-risk ledger. The reference is a
simulation-based posterior-mean baseline plus profile-likelihood estimators,
not local `1/sqrt(I)`.

### Minimax

For fixed `B` and omega, optimize

```text
min_(phi,psi) max_(alpha,a0,b in declared cells)
    E_theta[(g_psi(f_phi(X))-alpha)^2].
```

The computational inner problem uses a finite adversary grid with continuous
projected-gradient refinement. Final worst-case evaluation is performed by a
fresh optimizer and seeds that were unavailable to training. A prior average
over alpha inside the max is a different objective and must be labeled
distributionally robust Bayes risk, not strict minimax risk.

## 4. Mandatory baselines

1. Exact full likelihood/profile MLE in the declared parametric family.
2. Efficient-score one-step estimator at each local cell.
3. Local Whittle and bias-reduced/local-polynomial Whittle estimators.
4. Weighted-periodogram linear minimax solution.
5. Log-width generalized least squares.
6. Inherited summary MLP and raw CNN diagnostics.
7. Trainable power-law/MSN-style summary head.

Learned models are compared with these procedures on the same loss, parameter
set, sample count, and RNG-independent evaluation data.

## 5. Preregistered stability gates

Before the first full training sweep, its experiment file must freeze numeric
tolerances for:

1. **Adversary improvement:** extra inner-max steps cannot lower discovered
   worst-cell risk beyond tolerance.
2. **Class nesting:** independently evaluated worst-case risk is
   nondecreasing in `B` for every fixed model.
3. **Grid refinement:** doubling nuisance-grid density changes worst-case
   risk by less than the declared tolerance or triggers another refinement.
4. **Restart stability:** at least five training seeds; mean, SEM, range, and
   failure count reported. Seed selection is prohibited.
5. **Data processing:** induced representation information cannot exceed the
   exact full ceiling beyond estimator uncertainty.
6. **Boundary handling:** no free-omega Fisher certificate at `b=0`.
7. **Holdout adversary:** final maximization uses fresh initializations and
   cannot reuse training-adversary state as its only start.

## 6. Primary outputs

- Worst-cell MSE and RMSE for Bayes and minimax systems.
- Bayes-risk/minimax-risk trade-off, without converting either to Fisher
  fractions.
- Local induced-information fraction over the fixed-omega parameter grid.
- Learned effective weight profile versus the exact linear-class profile.
- Failure ledger for optimizer invariants.

Symbolic distillation, Binder/Ising experiments, representation convergence,
and foundation encoders remain gated extensions. They do not enter the first
training sweep.
