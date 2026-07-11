# Overlap memo — TopoFisher (arXiv:2605.07720)

Read 2026-07-11: abstract, introduction, Fisher formulation, Gaussian-random-
field benchmark, conclusions, and Fisher evaluation/training appendices.

## Material overlap

TopoFisher is a direct near-neighbour, not merely an adjacent method. It learns
low-dimensional summaries by maximizing local Gaussian Fisher information,
uses two-dimensional Gaussian random fields with an analytically known
full-field Fisher matrix, invokes the data-processing ceiling, reports the
fraction of total information retained, freezes learned components for a
simulator-transfer evaluation, and runs five seeds. This invalidates the broad
claim that no learned-summary benchmark grades encoders against a known Fisher
ceiling.

## Remaining distinction

The projects differ on the object being certified.

1. TopoFisher estimates summary information with a local Gaussian mean-
   derivative approximation and locally constant covariance. This project
   estimates the exact transformed-experiment score information by cross-
   fitted regression of analytic likelihood scores on a frozen representation.
2. TopoFisher's controlled GRF parameterization makes its two parameters
   Fisher-orthogonal at the fiducial point. This project treats amplitude and a
   physically normalized correction direction as nuisances and reports the
   Schur-complemented effective information for the target.
3. TopoFisher studies in-distribution Fisher optimization and a simulator
   transfer. It does not train or certify worst-case performance over a nested,
   declared parametric ambiguity class, and it does not pair the local ceiling
   with exact raw-field KL and Le Cam floors.
4. This project's certificate protocol treats non-PSD induced information,
   data-processing violations, estimator disagreement, and cross-seed failures
   as invalid results. The cross-omega audit demonstrates that this strictness
   is consequential: only two of five task cells pass the unchanged all-seed
   gate.

## Repositioning decision

Broad "first exact-ceiling representation benchmark" language is retired.
The defensible contribution is the combination of structured physical shift,
nuisance-adjusted conditional-score certification, explicit local/Bayes/
minimax ledgers, nonlocal floors, and a durable failure protocol. TopoFisher
must be cited as the closest learned-summary and controlled-GRF predecessor.

The result also changes the development priority: reproducing another generic
Fisher-maximizing encoder is low value. Improving finite-sample resolution of
the nuisance-adjusted certificate and demonstrating uniform validity over the
declared task grid are higher-value scientific targets.

Source: https://arxiv.org/abs/2605.07720
