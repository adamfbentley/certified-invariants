# Scientific contribution map

## Foundational reasoning

The project asks a narrow question: how much nuisance-adjusted information
about a target parameter survives a learned representation under a declared
physical shift? The clean testbed is a Gaussian sequence model with

`log S(k) = a0 - (1+2 alpha) log k + b (k/k_ref)^omega`.

Omega is fixed per task. This avoids the nonregular boundary where omega is
unidentified at zero correction. The target is alpha; log amplitude and the
correction coefficient are nuisances. Local information, Bayes risk, and
minimax risk remain separate ledgers.

For a frozen representation T, the exact population identity is

`I_T = E[E[s(X)|T] E[s(X)|T]^T]`.

The alpha certificate is the nuisance Schur complement of this matrix divided
by the corresponding exact full-field effective information. Cross-fitted
score regression prevents self-inclusion. Cross moments avoid positive null
bias; non-PSD estimates, ceiling overshoots, and invalid bootstrap Schur
complements remain visible.

## What changed after execution

| Question | Evidence | Disposition |
|---|---|---|
| Is the inherited ambiguity class valid? | Symmetric rational U cells cross spectral poles. | Replaced by a positive normalized log-spectrum class. |
| Is raw-vs-summary global headroom large enough for the original discovery path? | Validated median global ratio 1.967x, below the preregistered 2x gate. | Pivoted to the certified-benchmark track. |
| Can generic learned raw features retain much exact information? | Generic CNN mean q 5.01% at omega=1; tiered cross-omega means 2.04–6.52%. | Valid local certificates, but weak extraction and no hardness-tracking claim. |
| Is the certificate calibrated at the ceiling? | Exact-score control recovers q=1 within 0.16% in all five omega cells; all intervals cover exact Ieff. | Certificate validated at both null/low-information and ceiling regimes. |
| Does a physics-aligned architecture close the gap? | Local spectral-power encoder mean q 99.13%; analytic lower bound ≥99.983% across 25 omega/seed runs. | Stage-1 within-20%-of-ceiling gate passed for local fiducial encoders. |
| Is near-ceiling performance interpretable? | Composite score-weight error 0.55%; worst sufficient-subspace angle 1.05 degrees. | Exact whitened score operator recovered up to bottleneck coordinates. |
| Can one 3D encoder tolerate correction shift? | Shared b-interval encoder has worst analytic q lower 99.26%, including held-out points. | Correction-class robustness passed. |
| Can the simulation trainer learn one 3D encoder over alpha and correction? | Worst q falls to 38.01%; seed CV 25.0%. | The simulation training objective fails. |
| Is that a representation-capacity limit? | Pooled 6D scores retain >99.9997%; direct population smooth-max optimization finds 3D worst q ≥99.802% across five starts. | No: a robust 3D subspace exists numerically; the gap is objective/optimization. |

## Positioning after literature audit

TopoFisher already learns summaries on controlled Gaussian random fields and
grades them against known total Fisher information. Broad priority on an
"exact-ceiling representation benchmark" is therefore retired. The narrower
live contribution is the combination of:

- a declared, physics-derived parametric shift;
- exact nuisance-adjusted conditional-score certificates for frozen features;
- local, Bayes, and minimax ledgers that are not merged;
- exact raw KL/Le Cam floors paired with local ceilings;
- explicit finite-sample certificate tiers and durable failed gates;
- an analytic population lower-bound certificate for linear spectral
  representations under non-identity feature covariance;
- a sharp separation between representation capacity and training-objective
  failure using an exact population robust-subspace answer key.

This combination was not found in the targeted 2026-07-11 pass, but the pass
was not systematic enough to authorize priority language.

## Claim boundaries

Permitted:

- all 25 generic raw CNN models have tiered local certificates;
- generic CNNs retain only a few percent of effective information;
- local spectral-power encoders recover the exact score subspace and exceed
  the 80%-of-ceiling gate;
- one 3D encoder is robust across correction b at fixed alpha and omega;
- the original simulation trainer fails at 3D and 6D and passes at 9D;
- a direct population objective produces reproducible 3D robust-subspace
  candidates above 99.8% worst-cell q;
- a two-stage analytically supervised 3D encoder (Experiment 25) matches
  the population worst-q bar (~0.9986); analytic supervision is required.

Not permitted:

- first exact-ceiling learned-summary benchmark;
- uniform Tier-1 reliability for the generic CNN sweep;
- q greater than one as real extra information;
- monotone tracking of analytic principal-angle hardness by learned q;
- a claim that nine dimensions are intrinsically required;
- a proof that the numerical 3D candidate is globally maximin-optimal;
- global sufficiency of the local fiducial spectral encoder;
- a single encoder robust to free omega; omega remains a fixed task coordinate;
- a claim that F-18 or the simulation-only rectangle is closed; Experiment 25
  is a different estimand.

## Highest-value next science

The next scientific expansion should be selected deliberately rather than by
continuation pressure. The strongest options are:

1. DONE as a supervised translation (Experiment 25): the population
   smooth-max objective was translated into a two-stage analytically
   supervised 3D encoder matching the ~0.9986 worst-q bar. Remaining fork:
   (a) own that analytic-supervision boundary in the paper, or (b) a true
   simulation-only 3D close of F-18.
2. derive a global or certified near-global maximin result for the 3D linear
   subspace, beyond multi-start numerical evidence;
3. add non-Gaussian fields only after the robust linear answer key.

Sharing one encoder across omega is deferred from v0.1 because it changes the
fixed-task estimand and reopens the nonregular-boundary convention.
