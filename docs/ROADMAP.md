# Roadmap — stages, gates, kill criteria

Scope contract: **Stages 0–2 are the core project.** Under time pressure
Stage 2 drops to future work FIRST; Stage 1 alone is a complete project.
Stage 3–4 are the long-term trajectory and appear in proposals only as
hypotheses.

**PATHWAY DECISION EXECUTED 2026-07-11:** Experiment 01 triggered the
predeclared `<2x` median-headroom pivot. The active core is now the certified
benchmark track below. The former rediscovery/convergence stages remain in
this file as deferred hypotheses, not current deliverables. Decision ledger:
`results/01_report.md`.

## Stage 0 — Extraction + the coherence check (months 1–2)

1. Port testbed + ceilings from `legacy/` into `src/certinv/` with the
   original gates as pytest tests.
2. **Experiment 00:** reproduce the exp81 gate suite and the 1.15×/1.50×
   baselines in this repo. GATE (blocking): all gates pass; baseline FIM
   ratios within 10% of `legacy/baseline_results_exp81.json`.
3. **Experiment 01 — the headroom computation (pathway entry gate):**
   recompute Level-0 vs Level-2/3 floors with a SINGLE field-level
   adversary (ν, ν₂, ω̃ class) projected onto each observable — fixing the
   parent's non-nested-classes flaw (exp81 anomaly 7). Nested by
   construction ⇒ data-processing ordering guaranteed.
   GATE: raw-field floor ≤ summary floor at every (U, m) cell (violation =
   bug). DECISION: if median headroom (summary floor / raw floor) < 2×,
   the discovery pathway is starved — pivot the project to the certified-
   benchmark track and record the pivot here. If ≥ 2×, the headroom
   figure becomes the proposal's key figure.
   ADDITIONAL OUTPUT (2026-07-08, SCORE_GEOMETRY.md §5): report the
   I_eff-vs-floor gap as a function of U — free to compute here, and it
   is the local→global robustness transition in one figure.
4. Read the two mandatory near-neighbour papers (LINEAGE.md, debts);
   write one-page overlap memos into docs/. [2026-07-11: both debts
   discharged; see docs/literature/overlap_2601.22751.md and
   overlap_2605.08541.md. The release audit additionally identified
   TopoFisher as a material neighbour and retired broad exact-ceiling priority
   language; see overlap_2605.07720.md.]
5. **The partial-information ceiling (added 2026-07-08, pre-Stage-1):**
   derive the semiparametric effective Fisher information for α with the
   (ν, ν₂, ω̃) class as nuisance tangent space,
   I_eff = I_αα − I_αν I_νν⁻¹ I_να — closed form in the Gaussian family,
   like the raw ceiling. Deliverables: (a) an EXACT ceiling for the
   adversarial regime, pairing with (not replacing) the Le Cam floors,
   which remain the non-local/worst-case object; (b) the efficient
   (Neyman-orthogonalized) score function as the analytic answer key for
   what the minimax-optimal representation should converge to — extends
   rediscovery (Stage 1.3) into the adversarial regime; (c) a new standing
   invariant: no encoder's certified information under the class may
   exceed I_eff (extends methodology #3), and ordering/consistency checks
   between I_eff and the floor machinery are preregistered before either
   is used in a claim. Anchors: Bickel–Klaassen–Ritov–Wellner;
   Neyman orthogonality / DML (arXiv 1608.00060). Mostly algebra; do it
   in Stage 0 so Stage 1's targets are known in closed form.
   COMPANION TASKS (2026-07-08; revised same day per SCORE_GEOMETRY_II):
   (i) Hunt–Stein check RESOLVED mostly negative — the log(1+ν₂k^(−ω̃))
   family is not a group action (composition generates k^(−2ω̃) terms),
   so no invariance theorem for the correction class; the narrowed live
   question is the reparameterized exponential-correction family
   log S + ν₂k^(−ω̃) at fixed ω̃ (a true translation action, unbounded
   ν₂ only). (ii) Compute the principal angle between target and
   nuisance score subspaces as a function of (ω̃, k-window) — the
   benchmark's analytic hardness knob; checks confirm angle ∝ ω̃ and
   only ~log L window improvement (docs/checks/). (iii) DAVIES BOUNDARY
   (SCORE_GEOMETRY_II trap T1, blocking convention): ω̃ is unidentified
   at ν₂ = 0 — the joint (ν₂, ω̃) FIM is singular there and LAN fails.
   Every ceiling/floor computation must either fix ω̃ per cell or treat
   the boundary explicitly; experiment 01's grid must adopt one of
   these conventions BEFORE running.
6. **Experiment 00a (blocking pre-gate for G-00-4):** verify the
   encoder-FIM estimator itself on summaries with analytically known
   information, plus the uncertainty-reporting protocol for all FIM-ratio
   gates. See experiments/00a_fim_estimator_gate.py. Rationale: every
   certified claim in this repo is a ratio whose numerator is an
   ESTIMATED information; the parent caught a KDE self-inclusion bias in
   exactly this machinery. The estimator gets its own gate before
   anything consumes it.

7. **COHERENCE PHASE (added 2026-07-08 after external review [GPT] —
   blocking before experiment 01 and all Stage-1 training):**
   a. **Chart declaration.** The legacy α-derivative holds z+ω̃ fixed
      (documented in dlnS_dalpha_formula); the (α, ω̃)-chart gives
      ∂_α log S = −2 log k exactly. Naive I_αα differs 41% between
      charts at ν₂=0.5 — but I_eff is chart-invariant once ω̃ is in the
      nuisance set (verified; docs/checks/score_geometry_checks_v2.py).
      RULE: adversarial-regime certificates use I_eff only; the benign
      regime and all floors declare their chart explicitly.
   b. **Three ledgers, never merged without a theorem:** local
      information efficiency (I_eff-relative), prior-integrated Bayes
      risk, worst-case minimax risk. The inherited 1.15×/1.50× numbers
      mix a prior-averaged RMSE with a local 1/√I reference at a
      representative point — keep them as diagnostics, never quote as
      information fractions.
   c. **Floor reporting requirements** (port precondition for
      floors.py): every floor states its exact parameter set (endpoints
      constrained to the declared training interval), the
      least-favourable pair, divergence convention, the loss it bounds,
      and the theorem + constants used (e.g. the Δα/4 Le Cam
      conversion — never compare RMSE to Δα raw).
   d. **Representation ≠ estimator.** Stage-1 architecture rule: split
      X → f_φ(X) = Z → g_ψ(Z) = α̂; freeze f_φ and certify Z
      independently of the head. The inherited CNN outputs a scalar α̂
      and is an *estimator* baseline, not a representation result.
   e. **The certificate is the conditional-score identity:**
      I_T = E[E[s|T] E[s|T]ᵀ], Schur-complemented for nuisances, giving
      q_T = I_eff,T / I_eff,X ∈ [0,1] — the literal "fraction of
      available information." Estimate by cross-fitted regression of the
      analytic score on the frozen representation (no KDE, no
      self-inclusion). Experiment 00a is redesigned around this.
   f. **Ambiguity-class physical validation:** document positivity/
      stability of S(k) over the class (esp. ν₂ < 0 near the pole);
      separate physically-plausible cells from adversarial stress-test
      cells; check perturbativity at large U. Also note (α, D, ν)
      partial redundancy at ν₂=0 (D and ν are jointly one amplitude).

### Stage-0 execution ledger (2026-07-11)

- **Clean chart + score/Fisher port: PASS.** `certinv.testbed` now uses the
  identifiable `(alpha, log(D/nu), nu2/nu, omega)` chart and exposes the
  legacy fixed-absolute-exponent direction only by an explicit name.
- **Experiment 00a: PASS.** Conditional-score information recovery passed
  analytic linear/quadratic, phase-null, and deterministic-coarsening gates.
- **Experiment 00c: BLOCKING FINDING against the inherited class.** The
  `U={0.5,1,4}` symmetric rational grid is not feasible under positivity on
  the full design (67/84, 76/84, and 84/84 cells infeasible respectively).
  Silent boundary saturation is prohibited. See `results/00c_report.md`.
- **Candidate-class disposition:** proceed with the positive normalized
  log-spectrum class
  `log S = a0-(1+2alpha)log k + b(k/k_ref)^omega`, where `|b|<=B` is the
  maximum log-spectral distortion on the observed band. The rational family
  remains a legacy comparator, not the Stage-1 ambiguity class. Rationale:
  `docs/AMBIGUITY_CLASS.md`.
- **Experiment 01a: PASS.** Exact raw-field Le Cam geometry passed class
  nesting, sample monotonicity, KL-threshold, and parameter-bound gates.
- **Experiment 01b: PASS.** Cross-fitted summary recovery of the full
  efficient-score direction passed all estimator gates.
- **Experiment 01c: FAIL at G-01c-4.** The `omega=2.5` induced-information
  Schur complement was bootstrap-unstable. The failure remains in the ledger.
- **Experiment 01d: PASS.** The preregistered doubled-replicate check reached
  93.23% valid bootstraps at `omega=2.5`; no further rerun was needed.
- **Current quantitative status:** local fixed-omega raw-vs-width headroom is
  large (about 5.8–7.3x in information-derived RMSE scale across stable cells),
  but the original global raw-vs-summary Le Cam ratio remains pending. These
  objects are not merged.
- **Experiments 01e/01f/01g/01h:** the moment-surrogate global median was
  1.967x. Two intermediate kNN validation schemes failed and remain in the
  ledger. The preregistered high-sample audit (01h) passed all eight
  median-determining cells, establishing that their surrogate crossings were
  too large at the simulation estimator's resolution. **Disposition: pivot
  to certified-benchmark track.** Raw-field claims are analytic; global-width
  claims remain simulation-validated and carry that label.

## Active certified-benchmark track

1. Package the valid log-spectrum testbed, exact likelihood/score/Fisher
   APIs, raw Le Cam optimizer, and conditional-score certificate.
2. Complete classical baselines: profile MLE, efficient-score one-step,
   local Whittle, and bias-reduced Whittle.
3. Implement the three training/evaluation ledgers in
   `docs/STAGE1_OBJECTIVE.md`: benign, Bayes, and strict minimax.
4. Certify frozen bottlenecks against exact full-data ceilings across the
   fixed-omega grid; keep prediction risk and representation information
   separate.
5. Release reproducible experiment specifications, result schemas, failure
   ledgers, and a pip-installable benchmark package.
6. Re-run a logged literature audit before any novelty or priority language.

### First benchmark sweep disposition (2026-07-11)

- Bayes summary training completed five seeds with worst MSE
  `0.021885 ± 0.000775`, slightly better than the constant-0.5 reference
  `0.022500`, and seed CV 0.079.
- Hard-max minimax, exponentiated-gradient group DRO, and fixed smooth-max
  training all failed unchanged worst-risk/stability gates. Smooth max was
  stable but worse than the constant estimator. Per the standing fallback,
  the active method is now **Bayes training + independent worst-case
  evaluation**. A new minimax-training attempt requires a new algorithmic
  proposal, not hyperparameter continuation.
- The first Bayes bottleneck's induced-information Schur complement remained
  bootstrap-unstable after the preregistered doubling to 16 certificate
  datasets (87.49% valid vs 90% required). Its representation-information
  claim is retired. Prediction-risk results remain valid in their own ledger.
- Durable record: `results/FAILURE_LEDGER.md`.
- Score-directed width bottlenecks then failed the all-seed PSD gate (2/5
  valid), confirming that changing the objective did not rescue the lossy
  summary channel.
- **Experiment 06 raw-field score bottlenecks: PASS.** All five seeds produced
  PSD, nonleaking certificates with estimator disagreement below 10%; mean
  nuisance-adjusted information fraction `0.0501 ± 0.0147`. This is the first
  certified learned-representation result on the replacement benchmark.
- **Experiment 07 doubled training budget: FAIL.** The valid-seed mean rose to
  `0.0656 ± 0.0158`, but one of five seeds lost PSD certification. The
  validated default remains 600 steps; more optimization is not treated as an
  unconditional improvement when certificate reliability falls.
- **Experiment 08 cross-omega generalization: FAIL overall.** The frozen
  Experiment-06 configuration passed all five certificates at `omega=0.5`
  and `1.0`, but only 4/5 certificates were PSD at `omega=0.3`, `1.5`, and
  `2.5`. All valid runs had matrix-estimator disagreement below 0.5%, so the
  failure is localized to nuisance-adjusted Schur resolution rather than a
  broad score-regression mismatch. Analytic principal angle rose monotonically
  from 9.67 to 41.23 degrees, while learned q did not (`Spearman rho=0.40`,
  descriptive `p=0.50`). The omega=1 claim remains valid locally; no uniform
  cross-omega robustness or hardness-tracking claim is permitted.
- **Experiment 09 release validation: PASS.** A PEP 517 wheel builds and
  installs into an isolated target, reports version `0.1.0`, exposes all 25
  frozen tasks, evaluates the structured analytic ceiling, and excludes
  experiments, results, tests, and legacy assets. This is a packaging gate,
  not an assertion that an external package index publication has occurred.
- **Release literature audit executed.** TopoFisher (2605.07720) materially
  overlaps the original exact-ceiling GRF benchmark premise, so broad priority
  language is retired. Both inherited mandatory reads are now discharged. The
  live positioning is the narrower combination of structured shift, nuisance-
  adjusted conditional-score certification, strict invalidity gates, and
  paired nonlocal floors; see `docs/literature/LOG.md` Pass 2.
- **Experiment 10 failed-seed resolution: PASS.** Replaying the identical
  deterministic models with eight independent 30,000-sample certificate
  datasets resolves all three Experiment-08 failures. Bootstrap valid fractions
  are 1.0000, 0.9977, and 0.9132 at omega 0.3, 1.5, and 2.5 respectively; the
  last cell is valid but visibly fragile.
- **Experiment 11 tiered scorecard: PASS.** All 25 model/seed cells have a
  valid certificate: 22 at Tier 1 and three at Tier 2. This does not rewrite
  the uniform Tier-1 failure. Mean q is non-monotone in analytic hardness
  (`rho=0.40`, descriptive `p=0.50`). Absolute induced information has a
  stronger five-cell association (`rho=0.90`, descriptive `p=0.037`), but that
  partly reflects the mechanically increasing exact ceiling and is not an
  architecture-discovery claim. Protocol: `docs/CERTIFICATE_TIERS.md`.
- **Experiment 12 exact-score positive control: PASS.** Across all five omega
  cells, the replicated certificate recovers the known q=1 representation
  within 0.16%; all five intervals cover the exact effective information and
  mean Fisher-matrix errors are below 0.38%.
- **Experiment 13 spectral-power encoder: FAIL at Tier 1, architecture gate
  reached.** Mean q is `0.9913 ± 0.0060`, minimum seed q `0.9697`, versus the
  generic CNN's `0.0501`. Two single-dataset point estimates exceed one by
  0.18% and 0.14%, so the unchanged nonleaking gate fails.
- **Experiment 14 near-ceiling resolution: PASS.** Eight-by-30,000 replicated
  audits resolve both overshoots. Seed 2 has q=0.99993. Seed 4 has q=1.00418,
  but its 95% induced-information interval includes the exact ceiling and its
  lower endpoint does not exceed it. No estimate is clipped. The spectral-
  power architecture meets the Stage-1 within-20%-of-ceiling gate under the
  tiered uncertainty protocol; Experiment 13 remains a Tier-1 failure.
- **Experiment 15 score-operator recovery: PASS.** Five seeds recover the
  exact whitened-score composite map with 0.55% mean relative error; every
  target-column cosine exceeds 0.99988 and the worst sufficient-subspace angle
  is 1.05 degrees. Near-ceiling information corresponds to answer-key recovery
  up to bottleneck coordinates.
- **Experiment 16 analytic cross-omega certification: PASS.** The population
  linear-readout lower bound `G^T P_A G` removes Monte Carlo boundary noise.
  Across all 25 omega/seed runs, minimum q lower bound is 0.99983, every
  full-minus-induced Fisher residual is PSD, and the worst subspace angle is
  1.09 degrees. Scope: separately trained local fiducial encoders with point-
  specific normalization. A shared encoder over the correction interval is
  the next robustness gate.
- **Experiment 17 correction-shared encoder: PASS.** One 3D encoder per seed,
  normalized at the fixed b=0 reference and trained only at b endpoints and
  center, has minimum analytic q lower bound 0.99256 across 25 evaluations,
  including held-out half-steps. Worst-cell seed CV is 0.18%.
- **Experiment 18 full alpha-by-correction rectangle: FAIL.** With the same 3D
  bottleneck, worst q lower bound falls to 0.38011 at alpha=0.35, b=0.25 and
  worst-cell seed CV rises to 25.0%. This is a robust-compression capacity/
  optimization failure, not a certificate artifact.
- **Experiment 19 preregistered dimension audit: PASS at 9D.** The fixed set
  `{6,9}` was run without intermediate tuning. Six dimensions still fail
  (worst q 0.76017, CV 5.32%); nine dimensions pass every one of 125
  evaluations (worst q 0.85495, CV 3.29%). Nine is the smallest passing
  dimension among tested `{3,6,9}` only; no claim is made about 7D or 8D.
- **Experiment 21 pooled subspace candidate: PASS and diagnostic correction.**
  Pooled exact-score SVD gives worst q 0.7603 at 3D, 0.9999978 at 6D, and
  effectively one at 9D. Thus the simulation-trained 6D failure is not a
  capacity result; its objective/optimizer misses an available robust subspace.
- **Experiment 22 population smooth-max subspace: PASS.** Directly optimizing
  the exact worst-cell information objective yields 3D candidates with worst q
  0.99802–0.99891 and 6D candidates above 0.99999774 across five starts. The
  full rectangle is therefore numerically compressible to three coordinates.
  Experiments 18/19 diagnose simulation-training failure, not an intrinsic
  dimension cost. These are reproducible numerical candidates, not a proof of
  global maximin optimality.
- **Experiment 23 answer-key-guided simulation: FAIL at G-23-5 MSE.** min
  worst q 0.98562. Last-100 score MSE failed; q gates passed. Analytic robust
  supervision is part of training; this is not a simulation-only encoder
  result.
- **Experiment 24 efficient-score-aligned simulation: FAIL at G-24-6/7 MSE.**
  min worst q 0.98969. Last-100 MSE and oracle-gap failed; q gates passed.
  Not simulation-only. Documents 3D full-score oracle MSE ~0.47, so the
  Experiment-23 MSE gate was geometrically impossible.
- **Experiment 25 centered two-timescale simulation: PASS.** min worst q
  0.99859 (mean 0.99865, CV 5.8e-5), matching Experiment 22 numerically.
  Claim boundary required: analytic centering and robust supervision are
  part of training; this is not a simulation-only close of F-18.

## Deferred Stage 1 — Rediscovery where truth is known

1. Formalise the minimax objective: min over encoders, max over the
   declared nuisance class (the irrelevant-operator family), of estimation
   risk for the target. Written spec + preregistered training-stability
   gates BEFORE any training run.
2. Train encoders under (a) benign, (b) prior-marginalised (Bayes),
   (c) worst-case (minimax/DRO) regimes. Grade all against exact ceilings;
   measure the Bayes-vs-minimax gap in representation space — with the
   Stage-0.5 partial-information ceiling as the exact adversarial
   benchmark and the efficient score as the known minimax target.
   Architecture candidate list must include an MSN-style trainable
   power-law summary head (docs/literature/overlap_2601.22751.md) as a
   baseline alongside the MLP/CNN. Baseline set must also include the
   LOCAL WHITTLE estimator (Robinson 1995) — the classical optimal
   summary for memory-parameter estimation; the testbed is a Gaussian
   sequence model and will be recognized as one (SCORE_GEOMETRY.md §3).
   DELIVERABLE: workshop paper ("certified feature learning with an exact
   answer key"). Headline figure (SCORE_GEOMETRY_II §II.1): learned
   effective weight profiles overlaid on the exact minimax curve family
   w*(k; U) — the linear-class answer key is a computable curve; the
   question is whether the network draws it. (Extraction of effective
   weights must use the expected-Jacobian construction, II §II.2 pin
   (iii), not raw input gradients.)
   GATE: best encoder within 20% of its ceiling in the
   benign regime (else architecture iteration before proceeding).
3. Symbolic distillation (GP / PySR) of trained encoders; test recovery of
   the analytically known sufficient statistics. Add the 2D Ising case;
   test Binder-cumulant rediscovery. In the adversarial regime, the
   rediscovery target is the Stage-0.5 efficient score function.
   ROUTE DECISION (must be written into the 1.3 spec before any
   distillation run — PySR on a raw-field CNN's input dimension will not
   work directly): (i) distill summary-space encoders only; (ii)
   Cranmer-style sparsify-then-regress on internal representations
   (arXiv 2006.11287); (iii) regress the encoder's scalar output against
   a library of known physical functionals. Pick per-encoder-class and
   preregister.
   GATE: distilled form provably equivalent to the known optimum where one
   exists. KILL: if distillation cannot recover KNOWN forms from
   near-ceiling encoders, the interpretability leg dies — publish that
   negative; continue with certified but uninterpretable encoders.

## Stage 2 — Convergence: the objectivity experiment (months 8–12, project core)

Ensembles across architectures/seeds/objectives; representational alignment
as a function of proximity to ceiling. Question: does approaching
optimality force convergence to the known sufficient coordinates — the
provable case of the Platonic Representation Hypothesis? Analysis layer over
Stage 1 ensembles; no new infrastructure. Either outcome is a result.

Design requirements (added 2026-07-08):
- PRIMARY metric is alignment to the KNOWN sufficient coordinates
  (absolute, unique to this testbed), with pairwise CKA as the secondary,
  literature-comparable metric. Ground truth makes the correlational
  pairwise design unnecessary as the headline.
- POWER ANALYSIS before Stage 1 training begins: the Stage-1 ensemble
  grid must be sized (runs per architecture × seed × objective cell) to
  detect a preregistered minimum effect (alignment-vs-ceiling-proximity
  slope) — since Stage 2 reuses Stage 1 runs, the ensemble size is fixed
  at Stage 1.1 spec time and cannot be patched later.
- The 2026 PRH-critique literature (docs/literature/ §6: evidence fragile,
  evaluation-regime-dependent) is the positioning frame: this is the one
  setting where the question has an exact referent.

## Stage 3 — Discovery where truth is unknown (extension track / stretch)

Aim the validated pipeline at non-Gaussian interfaces (KPZ / ballistic
deposition / Eden, regenerated — data pipelines exist in the parent repo).
Objective: a learned functional that cancels leading corrections — "the
Binder cumulant of KPZ," which does not exist. Certificates change form:
compute the floor of the learned observable's own ladder; validate by
preregistered blind transfer (train small L → predict larger L and across
class members, hash-committed before running).
SUCCESS CRITERION: the learned invariant achieves quotient-compatible
clustering (ARI ≈ 1) on the parent's six-system benchmark at L ≤ 256 —
the exact test the parent's exp62 provably failed with generic features.
KILL: if learned invariants do not beat hand-crafted baselines on blind
transfer, publish the negative with certificates.

## Stage 4 — Physics contact (long-term)

Large-L verification of any discovered invariant with an MC collaborator.

## Add-on experiments (opportunistic; non-blocking; drop before Stage 2)

Cheap analyses that reuse Stage-1 infrastructure and multiply audience.
Rules: none may gate anything; none may delay a Stage deliverable; each is
a results-layer script over already-trained models or frozen externals.

- **A1 — Information-extraction scaling curves.** Fraction-of-ceiling vs
  model size and training-set size across the Stage-1 grid. Scaling-law
  literature has no absolute ceiling; these would be the first saturation
  curves against an exact one. Marginal cost ≈ zero (reuses the grid).
  If run: preregister the classical c/N second-order-efficiency shape fit
  so the statistical-vs-optimization error decomposition is a declared
  analysis, not post-hoc (SCORE_GEOMETRY.md §6).
- **A2 — Frozen foundation encoders.** Pretrained vision encoders +
  linear probe on field snapshots, graded against the ceiling
  ("what fraction of the physics does a foundation model see: exactly
  X%"). Operationalises the parent's "generic features fail" motivation
  in the modern idiom; natural opening figure.
- **A3 — Grading objectives, not architectures.** Contrastive/SSL
  objectives vs supervised vs minimax on the same encoder, same grid:
  which training objective extracts the most Fisher information —
  a question currently unanswerable anywhere else.

Packaging note (impact lever): A1–A3 all feed the same endgame — releasing
the testbed as a PUBLIC benchmark (pip-installable, ceilings + floors +
certificate reporting) rather than a private experiment harness.
Evaluation infrastructure compounds; adoption by others is the main path
from "solid paper" to "significant contribution". Decide packaging scope
at the Stage-1 deliverable (workshop paper) point.

## Compute budget (to be filled at Stage 1.1 spec time — blocking)

The ROADMAP has time gates but the Stage-1 grid (3 regimes ×
architectures × seeds, sized by the Stage-2 power analysis) is the cost
driver, and minimax training multiplies per-run cost. Before the Stage 1.1
spec is frozen: estimate GPU-hours per cell, total grid cost, and the
maximum affordable ensemble; record here. A starved Stage 2 is the
likeliest silent failure mode of the whole plan — if the affordable
ensemble cannot meet the power requirement, descope Stage 2 NOW (per the
scope contract it drops first) rather than discovering it in month 9.

## Standing kill criteria

- Stage 0.3 headroom < 2× → pivot to the certified-benchmark track.
- Near-neighbour reads reveal direct overlap → reposition before any
  training run; log the repositioning here.
- Min-max training unstabilisable after budgeted effort (4 weeks) →
  fall back to prior-marginalised training + worst-case EVALUATION
  (still novel as a certificate, weaker as a method).
