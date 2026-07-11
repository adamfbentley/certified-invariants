# certified-invariants

**Certified representation learning: grading learned features against exact
information ceilings under structured, physically interpretable shift.**

Independent research project — Adam Bentley. Seeded by, and now
independent of, the `universality-discovery` physics project.

## The idea in three sentences

In most real domains the total information available to a representation is
unknown, so feature quality is judged only relative to downstream baselines.
Controlled Gaussian-field work such as TopoFisher has shown that learned
summaries can instead be compared with a known full-field Fisher ceiling. This
project targets the harder robustness version: nuisance-adjusted information
under a declared spectral ambiguity class, estimated from frozen features by
cross-fitted conditional scores and paired with nonlocal minimax floors. Any
apparent ceiling violation is treated as a leakage or estimator failure. The
release packages the likelihood, ceilings, floors, classical oracles, task
grid, and failure-audited representation certificate as a public benchmark.

## Honest status (2026-07-11)

- **Verified clean infrastructure:** identifiable spectral chart, exact
  score/Fisher/KL calculations, nuisance-adjusted ceilings, strict ambiguity
  feasibility checks, conditional-score representation certificates,
  profile-likelihood and local-Whittle baselines, and exact raw-field Le Cam
  floors. The independent suite currently contains 56 passing tests.
- **Extraction milestone complete:** all Experiment-00 gates pass, including
  five-seed reproduction of the inherited MLP/CNN diagnostics. Those ratios
  remain prior-RMSE/local-scale diagnostics, not information fractions.
- **Stage-0 decision executed:** the inherited symmetric rational ambiguity
  grid was invalid because many requested cells silently saturated at a
  spectral pole. A positive normalized log-spectrum class replaces it.
  Experiment 01 then triggered the preregistered `<2x` headroom pivot; see
  `results/01_report.md`.
- **Core contribution now in progress:** the certified public benchmark and
  Bayes-versus-minimax representation evaluation. Rediscovery, Binder/Ising,
  symbolic distillation, and representation-convergence studies are deferred
  until that benchmark is complete.
- **First certified learned-representation result in this project:** at the fixed local cell
  `(alpha=.5, a0=0, b=.1, omega=1)`, five raw-field score-directed
  bottlenecks retain `5.01% ± 1.47%` of exact nuisance-adjusted information;
  all five pass PSD, data-processing, and estimator-agreement gates. The
  matched width-summary bottlenecks fail PSD stability, so no summary
  information fraction is claimed.
- **Cross-omega limitation:** the unchanged five-seed protocol passes at
  `omega={0.5,1.0}` but fails the all-seed PSD gate at
  `omega={0.3,1.5,2.5}` (4/5 valid in each failed cell). The learned
  information fraction does not track analytic principal-angle hardness
  monotonically (`rho=0.40`, descriptive `p=0.50`). The omega=1 result is
  therefore a certified local-cell result, not yet a uniformly reliable
  encoder-family claim. See `results/08_report.md`.
- **Release gate:** Experiment 09 builds and installs the `0.1.0` wheel in an
  isolated target, exposes all 25 frozen tasks, reproduces the analytic
  ceiling smoke test, and excludes research-only experiments/results/legacy
  assets. This validates distributability; it does not mean the package has
  been published to an external index.
- **Tiered certificate scorecard:** the three failed Tier-1 seed/cells resolve
  under the predeclared higher-fidelity audit (eight independent 30,000-sample
  certificates, at least 90% valid bootstrap means). All 25 raw score-directed
  models are therefore certified under the tiered protocol, but the uniform
  Tier-1 protocol remains a recorded failure. Mean q spans roughly 2.0–6.5%
  across omega and does not track analytic principal angle monotonically.
- **Literature repositioning:** TopoFisher already grades learned summaries on
  controlled Gaussian random fields against known total Fisher information.
  Broad exact-ceiling priority language is retired. The live scientific target
  is nuisance-adjusted conditional-score certification under declared
  structured shift, paired with nonlocal floors and strict failure gates.
- **Near-ceiling architecture result:** the exact-score positive control
  recovers q=1 across all five omega cells. A learned rank-3 spectral-power
  bottleneck then reaches mean q `0.9913 ± 0.0060` at omega=1 (minimum seed
  `0.9697`), compared with `0.0501 ± 0.0147` for the generic CNN. Two Tier-1
  estimates slightly exceeded one; the replicated audit found both
  statistically compatible with the exact ceiling. Experiment 13 remains a
  Tier-1 failure, while Experiment 14 validates the ≥80% architecture gate
  under the tiered protocol.
- **Exact operator recovery:** across five omega=1 seeds, the learned composite
  operator has 0.55% mean relative error and the worst sufficient-subspace
  angle is 1.05°. Across all 25 fixed-omega/seed runs, an analytic population
  linear-readout certificate gives a minimum q lower bound of 0.99983 and a
  maximum subspace angle of 1.09°. This is a local fiducial positive result:
  normalization is point-specific, so it is not yet a single robust encoder
  shared across the correction interval.
- **Structured-shift result:** one 3D encoder shared across `b∈[-0.25,0.25]`
  retains at least 99.26% of effective information on a dense grid. Extending
  the simulation-trained 3D bottleneck across the full alpha-by-b rectangle
  fails (worst q 38.01%); 6D also fails while 9D passes. Analytic diagnosis
  shows this is not a capacity limit: pooled 6D scores retain >99.9997%, and a
  direct smooth-max population objective finds 3D subspaces with worst q
  ≥99.802% across five runs. The failure is in the simulation training
  objective/optimization, while the robust 3D representation exists
  numerically (not yet as a global-optimality proof).

## Structure

```
legacy/       verbatim source + result JSONs from universality-discovery (provenance frozen; do not edit)
src/certinv/  the clean package (ported incrementally from legacy/, gate by gate)
experiments/  numbered, preregistered; 00 = baseline reproduction (Phase-1 gate)
docs/         ROADMAP (stages+gates), LINEAGE (what transferred), METHODOLOGY (process rules), PROPOSAL, PLANNING_NOTES (review index), SCORE_GEOMETRY (structural reasoning note), literature/ (annotated link index + pass log)
tests/        ported verification gates (pytest)
results/      experiment outputs (JSON; committed)
```

## Rules of the road

1. Nothing in `legacy/` is trusted until re-verified by a ported gate in `tests/`.
2. Gates are preregistered and immutable; failures stand in the ledger.
3. Every performance claim is a fraction of a computed ceiling, or it isn't made.
4. Priority/novelty language requires a logged literature pass first.
5. Scope contract: Stages 0–2 (docs/ROADMAP.md) are the core project.
   Stage 2 drops first under time pressure. Stage 3+ is the extension track.

## Current milestone

Improve certificate resolution without exponent-specific tuning and prepare
the validated wheel for an eventual public release. Exact/classical oracles, the task manifest,
Bayes and attempted strict-minimax systems, independent worst-cell evaluation,
frozen-representation certificates, and the cross-omega scorecard are now
implemented and the isolated wheel gate passes; failed optimizer and certificate gates remain visible in
`results/FAILURE_LEDGER.md`.
