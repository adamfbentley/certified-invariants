# Certificate tiers and claim boundaries

The induced-information estimator is a cross moment between an out-of-sample
conditional-score prediction and the exact likelihood score. It avoids the
positive null bias of squaring a noisy fitted prediction, but its finite-sample
matrix need not be positive semidefinite. Indefiniteness is never clipped.

## Tier 1 — standard certificate

- one independent dataset;
- 12,000 observations;
- five-fold conditional-score regression;
- valid only if the cross-moment matrix is positive definite, the nuisance
  Schur complement exists, q is at most one, and matrix-estimator disagreement
  is below 10%.

Tier 1 is the release-default cost. Experiment 08 applies it uniformly to all
25 raw score-directed model/seed cells. Twenty-two pass and three fail.

## Tier 2 — resolution audit

- the identical deterministic training configuration and seed are replayed;
- eight independent certificate datasets of 30,000 observations each;
- cross-moment matrices are averaged before taking the Schur complement;
- 10,000 bootstrap resamples of the eight replicate matrices;
- valid only if the mean matrix is positive definite, at least 90% of bootstrap
  means have valid nonnegative Schur complements, q is at most one, and mean
  matrix disagreement is below 10%.

Percentile intervals are conditional on valid bootstrap resamples, so they are
reported together with the valid-resample fraction. They never replace it.

### Near-ceiling compatibility

At q=1, an unbiased finite-sample point estimate exceeds the ceiling with
nonzero probability. Experiment 12 calibrates this boundary using the exact
score representation. A point estimate above one still triggers a Tier-2
audit and remains visible. It is statistically compatible with data processing
only when the replicated mean is PSD, at least 99% of bootstrap Schur
complements are valid, the point lies within 5% of one, and the bootstrap lower
95% endpoint does not exceed the exact ceiling. A lower endpoint above the
ceiling is a failed leakage gate. No value is projected or clipped.

## Permitted claims

Experiment 11 may state that all 25 frozen model/seed cells are certified under
the tiered protocol. It may not state that the uniform Tier-1 protocol passed,
that certificate cost is exponent-independent, or that learned q tracks the
analytic hardness angle monotonically. Experiment 08 remains a recorded
uniform-budget failure.

Experiment 14 may state that the spectral-power architecture meets the
within-20%-of-ceiling gate under the tiered protocol. It may not rewrite the
Experiment-13 Tier-1 failure or report a point estimate above one as physically
meaningful extra information.
