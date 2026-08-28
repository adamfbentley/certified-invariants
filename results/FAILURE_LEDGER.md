# Failure ledger

Failures remain visible after successor experiments. A resolved failure is not rewritten as a pass.

| id | finding | disposition | status |
|---|---|---|---|
| F-00c | Inherited symmetric rational U grid infeasible | Replaced by positive normalized log-spectrum class | resolved_by_redesign |
| F-01c | omega=2.5 summary Schur bootstrap unstable at 8 replicates | Doubled-replicate 01d passed | resolved_by_preregistered_replication |
| F-01f/01g | Low-sample kNN summary KL disagreed with lognormal surrogate | High-sample 01h changed method/budget and passed pivot audit | resolved_by_higher_fidelity_validation |
| F-02 | Hard-max minimax training unstable and worse than Bayes | Method retired | standing_negative |
| F-02a | Exponentiated-gradient group DRO worse than hard max and constant | Method retired | standing_negative |
| F-02b | Smooth-max stable but worse than Bayes and constant | Activated Bayes-training plus worst-case-evaluation fallback | standing_negative |
| F-02c/02d | Bayes bottleneck induced-Fisher Schur below bootstrap PSD resolution | Representation-information claim retired for this model/cell | standing_negative |
| F-05 | Score-directed width bottlenecks still failed all-seed PSD certification | Width representation claim remains retired; moved objective to raw fields | standing_negative |
| F-07 | Doubling raw score-training increased valid-seed mean q but lost all-seed PSD reliability | Retained 600-step Experiment-06 configuration | standing_negative |
| F-08 | Frozen raw score configuration failed all-seed PSD reliability in three of five omega cells | Tier-2 replication certifies the three failed models; uniform Tier-1 and hardness-tracking claims remain prohibited | resolved_at_tier2_tier1_limitation_stands |
| F-13 | Two near-ceiling spectral-power Tier-1 point estimates exceeded q=1 | Replicated intervals are ceiling-compatible; retain Tier-1 failure and validate architecture only under tiered protocol | resolved_at_tier2_tier1_limitation_stands |
| F-18 | A 3D shared encoder failed the full alpha-by-correction rectangle | 3D/6D simulation-training failures stand; analytic and population objectives show robust 3D capacity, so the failure is optimizer/objective-specific | resolved_as_training_objective_failure |
| F-23 | Answer-key-guided simulation (3-score heads) failed last-100 score MSE (0.79-0.91 vs 0.05); q gates passed (min worst q 0.9856). 3D full-score oracle floor later measured ~0.47 so the MSE gate was geometrically impossible. | Successor 24 changed the simulation target to the efficient alpha score | standing_negative |
| F-24 | Efficient-score-aligned simulation failed last-100 MSE (0.27-1.09 vs 0.05) and oracle-gap (not within 0.03 of ~0.002). q gates passed (min worst q 0.9897). | Successor 25 added analytic centering, zero-bias heads, two-timescale split | standing_negative |

## First benchmark synthesis

Bayes-trained worst MSE: `0.021885 ± 0.000775`; constant-.5 reference: `0.022500`.

All three attempted minimax optimizers failed external gates. The active method is Bayes training with an independent worst-case evaluator. The first bottleneck's induced-information certificate is retired; risk performance is retained in its separate ledger. A subsequent raw-field score-directed bottleneck passed all five certificates at omega=1 and retains 5.01% ± 1.47% of exact effective information. Its frozen cross-omega generalization passed only two of five exponent cells at the uniform Tier-1 budget. Higher-fidelity Tier-2 audits certify the three failed models, yielding 25/25 tiered certificates while preserving the Tier-1 reliability limitation.
The physics-aligned spectral-power bottleneck then reaches 99.13% ± 0.60% of effective information (minimum seed 96.97%). Two Tier-1 overshoots are retained as F-13; replicated audits validate the architecture gate under the tiered protocol. Analytic subspace certificates then give a minimum 99.983% lower bound across 25 omega/seed runs. This remains a local fiducial result, not yet a shared representation across the correction interval.
A shared 3D encoder preserves at least 99.26% across correction b, but fails the full alpha-by-b rectangle. The preregistered capacity audit makes the weak objective pass at 9D, but pooled and direct population objectives recover near-perfect 6D and 3D subspaces. The scientific finding is an optimization-objective gap, not a robust representation-capacity limit.

2026-08-28: Experiments 23/24 fail translation MSE, not q. Experiment 25 PASS min worst q 0.99859 (mean 0.99865, CV 5.8e-5) matches the Experiment 22 population bar. Claim boundary: analytic population pretraining, exact point-wise centering, and robust q-loss are part of training; this is not a simulation-only close of F-18.
