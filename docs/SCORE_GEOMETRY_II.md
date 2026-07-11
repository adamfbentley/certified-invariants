# Score geometry II — extensions, verification, and corrections

**ADDENDUM 2026-07-08 (external review, GPT; verified against source and
recomputed — see docs/checks/score_geometry_checks_v2.py):**

1. **The v1 stand-in family had the correction sign inverted.** The
   actual simulator is S = D/(ν k^z + ν₂ k^(z+ω̃)): correction ∝ k^(+ω̃),
   IR-VANISHING — a genuine irrelevant-type correction. The v1 checks
   (and §II.3's "the testbed's correction is relevant-type/crossover"
   verdict) analyzed k^(−ω̃) and are WITHDRAWN as statements about the
   testbed. Recomputed on the true family: the hardness knob survives
   (I_eff/I_αα ∝ ω̃²; mechanism R² → 0.9998), but the L-scaling verdict
   INVERTS — relative identifiability *improves* with L (contamination
   is UV-side; added IR modes are clean).
2. **Chart dependence of the naive Fisher information is real** (GPT
   issue 2, numbers verified: I_αα = 457.34 with ω̃ fixed vs 269.40 with
   z+ω̃ fixed, the legacy dlnS_dalpha_formula convention, at ν₂=0.5,
   ω̃=1) — **but the certified object is chart-invariant**: with ω̃ in
   the nuisance set, I_eff is identical in both charts, because the two
   α-directions differ exactly by 2·g_ω̃ ∈ nuisance span (verified to
   machine precision). Resolution: certificates must always be
   nuisance-adjusted (I_eff), never naive I_αα, in the adversarial
   regime; the chart must still be declared for the benign regime and
   for floors. Standing check added to the v2 script.
3. All quantitative tables below (§1) are v1-stand-in numbers; treat as
   structure-illustrative only. The v2 script is authoritative.

Status: REASONING NOTE + NUMERICAL CHECKS, not preregistered results
(2026-07-08, Claude-assisted session). Part I is docs/SCORE_GEOMETRY.md;
this document extends it and CORRECTS it in places. Two independent
subagent passes were run: (A) a numerical falsification agent (numpy;
script preserved at docs/checks/score_geometry_checks.py; a generic
stand-in spectral family, NOT the legacy testbed conventions — re-run
against the ported testbed in Stage 0); (B) an adversarial theory
referee. Verdicts below cite those passes. Named references remain
model-knowledge-grade until read (methodology rule 7).

---

## 1. What survived numerical falsification (Part I core)

Model: log S = ν − (1+2α)log k + log(1+ν₂k^(−ω̃)), modes k_j = 2πj/L.

- **Fisher = Gram matrix of ∂log S** — confirmed; convention constant 1
  (one complex circular Gaussian per mode), ½ if real modes. FD-Hessian
  of exact KL and Monte-Carlo score covariance both agree (rel. err
  ≤ 1e-3 at finite h, →0 as h²; MC c = 0.999 ± 0.003).
- **I_eff (Schur) = squared projection residual** — confirmed to 1e-12
  even at cond(I_nn) ≈ 6.5e4. Notable magnitude: at (α=0.35, ω̃=0.5,
  L=256), I_αα = 457.3; I_eff = 61.8 with nuisance (ν, ν₂); I_eff = 2.6
  once ω̃ joins the nuisance set. The adversarial regime is not a small
  correction — it is a ~175× information collapse in this configuration.
- **Collinearity mechanism** — confirmed quantitatively: principal angle
  ∝ ω̃^1.01 as ω̃→0 (so I_eff/I_αα ∝ ω̃²); R² of fitting k^(−ω̃) by
  a + b·log k rises to 0.9998 at ω̃ = 0.02 and 1−R² tracks I_eff/I_αα.
- **Window scaling is weak** — relative identifiability I_eff/I_αα at
  fixed small ω̃ improves only ~log L (fit R² = 0.97 over L = 64…65536).
  Absolute I_eff still grows superlinearly in L (mode count × slowly
  improving angle) — see trap T3 below before quoting this.
- **Whittle shape check** — exact: with nuisance = amplitude only, the
  efficient weights ARE demeaned −2 log k (elementwise identity), the
  log-periodogram-regression shape.

## 2. Corrections to Part I (referee findings; apply before any write-up)

1. **Hunt–Stein demoted (Part I §4).** The correction family is NOT a
   group action — not even at fixed ω̃: composing 1+ν₂k^(−ω̃) factors
   generates k^(−2ω̃) terms; the log(1+·) family is a one-parameter
   family, not a group. Bounded classes are not orbits either, so
   Hunt–Stein licenses nothing for (ν₂, ω̃). What survives: (i) the
   unbounded amplitude action ν (true translation group, amenable —
   this is exactly why local Whittle profiles out amplitude); (ii) IF
   the testbed adopts the reparameterized correction
   log S ↦ log S + ν₂k^(−ω̃) (exponential corrections, fixed ω̃,
   ν₂ ∈ ℝ), that IS a genuine abelian translation action agreeing with
   the current one to O(ν₂²) — the invariance-reduction question is
   then live again for the unbounded fixed-ω̃ class. Everything else
   must be restated as tangent-space projection, i.e. the Schur
   complement we already have. The "theorem-shaped skeleton for
   rediscovery" claim is withdrawn in its Part I form.
2. **Pinsker is ancestry, not the load-bearing canon (Part I §3).** The
   testbed is unknown-VARIANCES (Pinsker's canon: unknown means, known
   variance), and the target is a 1-d functional, not the whole
   function. Correct citation frame: minimax estimation of functionals
   (Koshevnik–Levit; Ibragimov–Khasminskii; Donoho–Liu modulus
   geometry; Cai–Low) + asymptotic equivalence of spectral estimation
   to white noise on log-spectrum (Golubev–Nussbaum–Zhou 2010).
   Local Whittle (Robinson 1995) survives fully as the obligatory
   baseline; its corrections-to-scaling bias analysis exists
   (Andrews–Guggenberger local polynomial Whittle; Andrews–Sun).
3. **"Curvature" was the loose word (Part I §5).** The local-global
   floor/ceiling gap is governed by the global modulus of continuity
   over a NONCONVEX nuisance set; Donoho-theory sharp attainability
   needs convexity, so the modulus gives valid lower bounds only.
   The dominant mechanism here is degenerating information (the
   α-direction becoming tangent to the nuisance orbit as ω̃→0), which
   shrinks the radius of validity of the local approximation — not
   manifold curvature at a healthy point.
4. **Two O(1/N) stories were conflated (Part I §6).** Information loss
   of a statistic (Fisher/Rao/Efron; ΔI → const, so fraction = 1 − c/N)
   and second-order risk expansion of an estimator (Rao; Amari 1982)
   have the same shape but different constants and objects. Cite as
   Fisher/Efron information loss, Amari as geometric unification. And
   the c/N shape is a NULL HYPOTHESIS for encoder curves, not a
   theorem: architectural misspecification gives an O(1) floor, and
   optimization error need not scale like any power of N.

## 3. The extensions (Part II proper), with verdicts

### II.1 The minimax answer key is a curve — VERIFIED, with one reversal

Restrict to linear-in-periodogram statistics T_w = Σ w(k)(P_k/S₀(k)−1).
Worst-case bias is exactly (not approximately) convex in w for ANY
nuisance set, so the minimax weight profile w*(k) is a computable convex
program — closed form for two-point classes (verified: closed form and
SLSQP agree to 5e-7; risk interpolates exactly between the two CRB
endpoints 1/I_eff(ν-only) at U=0 and 1/I_eff(ν,ν₂) as U→∞; w* deforms
continuously, flipping sign at low k as it learns to null k^(−ω̃)).

CORRECTION found by the falsification agent: Part-II drafting had the
limit backwards — the efficient-score weights are the U→∞ limit of w*,
and the U→0 limit is the amplitude-only projection. Robustness to the
correction class is bought progressively as U grows.

The deliverable this creates: **the answer key is a curve, and the
network can be asked to draw it.** Train encoders across U; extract
their effective weight profiles (see II.2 for the honest extraction);
overlay on the exact w*(k; U) family. That single figure — learned
curves converging to (or missing) an exactly computed minimax curve as
robustness demand increases — is the most legible artifact this project
can produce for both communities.

Labeling obligations: it is a LINEAR-CLASS benchmark (locally safe since
scores are quadratic in the field; globally, nonconvex classes can favor
nonlinear estimators — Donoho–Johnstone lesson); T_w is a weighted sum
of exponentials, so variance-only risk accounting needs Lindeberg
control when weights concentrate at low k; the key is local at θ₀.

### II.2 Representations as points on a Grassmannian — SOUND once pinned

The clean construction: fix θ₀; work in L²(P_θ₀) with the Fisher inner
product; associate to encoder f the span of its centered outputs (or of
E[score | f]); alignment = principal angles to the sufficient span;
"fraction of information captured" = the induced-information ratio.
This is the exact object CKA proxies. Three pins required (referee):
(i) it is a tangent-space object at θ₀ — PRH-grade claims need
multi-θ₀ uniformity, since all first-order-efficient encoders align
trivially at a single point (trap T5); (ii) for encoders nonlinear in
the periodogram, use the span of E[∂_θ log p | f], not the raw output
span; (iii) extraction via input gradients equals the population
projection only for linear statistics — use an expected-Jacobian/Stein
argument or prove effective linearity. Near ω̃→0 empirical angles are
statistically unstable exactly where theory is most interesting —
report with uncertainty.

### II.3 The RG-information dictionary — DEMOTED to conjecture-with-crossover

Referee finding, important and physical: as parameterized, k^(−ω̃)
GROWS in the IR — deep-IR effective exponent drifts to α + ω̃/2 — so
this "correction" is a relevant-type/crossover perturbation, not a
textbook irrelevant operator (those enter as k^(+ω), vanishing in the
IR). The observed log L angle scaling is therefore pre-asymptotic
near-marginality (regime ω̃·log L ≲ 1), not evidence that "marginal =
log decay". Honest program: define the coarse-graining map precisely
(IR-cutoff shrinking ≠ UV-shell integration; different angle flows);
prove the principal-angle asymptotics under the true mode measure,
including the crossover at L* ~ ν₂^(1/ω̃); state the dictionary
(RG eigenvalue ↔ angle decay rate) as a conjecture about the regime
beyond L*, falsifiable by an operator whose angle decay is set by the
mode measure rather than its eigenvalue. Side benefit: recognizing the
testbed's correction as a crossover is itself physically interesting
and should be stated in the testbed documentation.

### II.4 The thermodynamic identity — TRUE, with the right words

Rigorous version: the natural parameter of the per-mode exponential
family is −1/S(k) (NOT log S), with the periodogram as sufficient
statistic; θ = (α, ν, ν₂, ω̃) indexes a CURVED subfamily. The correct
dictionary: β_k := 1/S(k) is a k-resolved inverse temperature conjugate
to mode energies P_k; the Fisher information for log-spectral
perturbations is an energy-fluctuation, SPECIFIC-HEAT-type response —
not the field susceptibility χ(k) ∝ S(k). So: "information ceilings are
response functions" is an exact identity here if one says specific
heat; "calorimetry for encoders" is admissible metaphor. The identity
is exact only for this static Gaussian model with independent modes;
say so when used.

### II.5 The wavelet prediction — KEPT, made falsifiable

Support: α acts as translation of log S linear in log k; the
established estimators in exactly this problem are wavelet-domain
(Abry–Veitch log-variance regression; Moulines–Roueff–Taqqu wavelet
Whittle; scattering-transform stability, Mallat/Bruna–Mallat). Logical
gap (referee): optimality does not select first-layer wavelets — the
sufficient statistic is the global spectrum, and any invertible filter
bank recombination is information-equivalent; wavelet emergence would
be architectural inductive bias meeting log-k task structure. The
falsifiable form: (i) the aggregated squared transfer function
Σ_c |ŵ_c(k)|² of near-ceiling CNNs converges to the certified w*(k),
and individual filters show constant-Q bandwidths (Δk/k ≈ const);
(ii) CONTROL: a nuisance localized in k (not log k) should break
constant-Q. Without both commitments the prediction is unfalsifiable.

## 4. New traps registry (referee; check before quoting any ceiling)

- **T1 — Davies' problem at ν₂ = 0.** ω̃ is unidentified when ν₂ = 0:
  the joint (ν₂, ω̃) Fisher matrix is singular on that boundary, LAN
  fails, and "exact Fisher information" is silently meaningless in a
  neighborhood of the benign base point with ω̃ free (Davies 1977/1987;
  Andrews–Ploberger). ANY certified ceiling quoted at ν₂ = 0 must
  either fix ω̃ or handle the boundary explicitly. This directly
  affects experiment 01 and Stage 0.5 — flagged in ROADMAP.
- **T2 — Discontinuity at ω̃ → 0.** I_eff ∝ ω̃² does not mean α is
  unestimable there: at ω̃ = 0 exactly the correction collapses into
  the (α, ν) span and the model simplifies. Ceiling-vs-ω̃ plots
  conflate two limiting problems; uniformity statements required.
- **T3 — Relative vs absolute under L.** The log L statement is about
  the RATIO I_eff/I_αα; absolute I_eff grows fast. Careless prose will
  read as "α unlearnable at large L", which is false.
- **T4 — Transfer out of the testbed.** Exact mode independence and
  quadratic sufficiency are testbed artifacts; for windowed/sampled
  fields the periodogram is only asymptotically independent, worst in
  the long-memory regime. Certificates are certificates for the
  sequence model; say it once, loudly, in every paper.
- **T5 — Grassmannian alignment at one θ₀ is weak PRH evidence.** All
  first-order-efficient encoders align locally; discrimination needs
  multi-θ₀ and/or higher-order (information-loss-grade) comparison.

## 5. Dispositions

1. w*(k; U) curve family → adopt as a Stage-1.2 deliverable figure
   (ROADMAP updated): "learned weight profiles vs exact minimax curve."
2. Grassmannian alignment (pinned version, multi-θ₀) → Stage-2 primary
   metric refinement (ROADMAP Stage 2 already requires alignment to
   known coordinates; the pinned construction is HOW).
3. Hunt–Stein companion task (ROADMAP Stage 0.5) → resolved mostly
   negative; remaining live question narrowed to the reparameterized
   exponential-correction family at fixed ω̃ (unbounded ν₂).
4. Davies boundary (T1) → new Stage 0.5 companion caution; experiment
   01 must fix ω̃ per cell or treat the boundary explicitly.
5. RG dictionary → recorded here as conjecture-with-crossover; revisit
   at Stage 3 entry where it becomes the certificate language question.
6. New references (all unverified until read) → literature README §7b
   extended: Donoho–Liu, Cai–Low, Golubev–Nussbaum–Zhou,
   Andrews–Guggenberger, Andrews–Sun, Abry–Veitch,
   Moulines–Roueff–Taqqu, Bruna–Mallat, Davies 1977/1987.
7. Numerical checks script → docs/checks/score_geometry_checks.py
   (exploratory, NOT a preregistered experiment; re-run against the
   ported testbed conventions in Stage 0).
