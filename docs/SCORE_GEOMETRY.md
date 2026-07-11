# The score-space geometry of the project — reasoning note

**SUPERSEDED IN PART by docs/SCORE_GEOMETRY_II.md (same day):** Part II
verifies §1–§2 numerically, but CORRECTS §4 (Hunt–Stein does not apply —
the correction family is not a group action; only the amplitude
reduction and a narrowed reparameterized question survive), demotes the
§3 Pinsker framing (right canon: functional-minimax, Donoho–Liu/Cai–Low),
reframes §5 (nonconvexity/degeneracy, not curvature) and §6 (two O(1/N)
stories conflated), and adds a traps registry (incl. the Davies boundary
at ν₂=0). Read II before citing anything from this file.

Status: REASONING NOTE, not results (2026-07-08, Claude-assisted session;
transcribed verbatim from the session's reasoning at Adam's request).
Nothing here is verified computation; derivations are standard-machinery
sketches to be checked during the Stage-0 port. Named theorems and
citations (Pinsker, Hunt–Stein, Robinson 1995, Amari) are from model
knowledge and MUST be verified on read before appearing in any write-up
(methodology rule 7). Actionable consequences are collected at the end.

---

**1. The score space is where everything lives.** The testbed is a
stationary zero-mean Gaussian field, so in Fourier it's independent modes
with variances S_θ(k). The log-likelihood is a sum over modes, and the
score for any parameter θᵢ is a weighted quadratic form:
Σₖ ∂ᵢ log S(k) · (|ĥₖ|²/S(k) − 1). Two immediate consequences. The
minimal sufficient statistic for the *whole family* is the periodogram
{|ĥₖ|²} — that's the "known optimum" the encoders chase. And the Fisher
matrix is Iᵢⱼ = ½ Σₖ ∂ᵢ log S(k) ∂ⱼ log S(k) — **a Gram matrix of
log-spectral derivative functions**. The entire information structure of
the project is the Euclidean geometry of a few functions of k:
∂_α log S, ∂_ν₂ log S, ∂_ω̃ log S.

**2. So identifiability is an angle, and the hardness dial is analytic.**
The partial information I_eff is the squared norm of the component of
∂_α log S orthogonal to the nuisance span — the efficient score is
literally an orthogonal projection in this function space. Now notice:
∂_α log S ∝ −log k (a log over the observable k-window), while a
correction-to-scaling term contributes ~k^(−ω̃). Over a *finite* window
of scales, log k is well-approximated by a small power shift — the two
directions become nearly collinear as ω̃ → 0. That near-collinearity is
the century-old curse of finite-size scaling (corrections confound
exponents), now expressed as a computable principal angle between score
subspaces. Two payoffs: the benchmark's difficulty is a *closed-form
knob* (choose ω̃, get a prescribed angle), and this is the same
mathematics as the MSN paper's Rayleigh limit (arXiv 2601.22751; see
literature/overlap memo) — their Gram-matrix conditioning over x^μ bases
is this theorem in deterministic clothing. One structure, three fields:
optical super-resolution, FSS corrections, exponent identifiability.

**3. The testbed has a secret identity: it's a Gaussian sequence model.**
Independent Gaussian coordinates with parameterized variance profile —
that is *the* canonical object of nonparametric statistics, the one
setting where minimax theory is complete down to constants (Pinsker's
theorem, Efromovich–Pinsker adaptation, Lepski's method for unknown
smoothness). And α-estimation in a fractional field is precisely
**memory-parameter estimation**, where the classical optimal summary
already has a name: the local Whittle estimator (Robinson 1995), whose
robustness to corrections-to-scaling has its own literature. This
matters three ways: it's a literature debt (a semiparametric statistician
will recognize the testbed on sight); it supplies the strongest classical
baseline — encoders should be graded against local Whittle, not only
against ceilings and generic MLPs; and it sharpens the pitch: encoders
are trained in the one arena where the classical answers are sharp
*including constants*, so "learned robustness" can be compared to
textbook-optimal robustness, not just bounded by it.

**4. The Binder cumulant is invariant theory, which turns the
rediscovery hypothesis into a theorem-shaped claim.** Why is the Binder
cumulant a ratio? Because it's built to cancel the leading
amplitude/scale dependence — it's an invariant of a group action.
Generalize: if the nuisance class is (or is well-approximated by) a
group acting on the data — amplitude scalings, leading-correction
shifts — then classical invariant theory says robust statistics are
functions on the quotient, and the **Hunt–Stein theorem** says that for
amenable groups the minimax procedure can be taken *invariant*. That
upgrades Stage 1.3 and Stage 2 from empirical questions to structured
ones: if Hunt–Stein applies to the class, the minimax-optimal encoder
must factor through the maximal invariant — so rediscovery of ratio-type
spectral statistics is *predicted*, not merely hoped, and Stage 2's
convergence question becomes crisp: all near-minimax encoders factor
through the same quotient map, hence agree up to reparameterization.
The genuinely open question — the one the parent's exp62–75 failures
make non-trivial — is whether *SGD finds the quotient*. That is a clean,
publishable reformulation of the PRH experiment: convergence is forced
by optimality *in theory*; does optimization deliver it?

**5. The floor-vs-ceiling crossing is a curvature measurement, not an
anomaly.** I_eff is the local (tangent-space) worst case; Le Cam
two-point floors are global (finite separation). They disagree exactly
where the model manifold curves — where local robustness fails to imply
global robustness. So the gap between them, as a function of the class
bound U, is the modulus of continuity of α over nuisance orbits (this is
the Donoho optimal-recovery geometry the parent project already brushed
against). exp81 "anomaly 7"'s crossing was the geometry announcing
itself. The headroom computation is a section through this same object.
Framed this way, experiment 01 isn't just a gate — it measures the
benign→adversarial phase boundary of the estimation problem.

**6. Even the scaling add-on has an analytic skeleton.** For parametric
problems, efficient estimators approach the ceiling like c/N with c
governed by model curvature (second-order efficiency, Amari's
information geometry). So fraction-of-ceiling-vs-data curves have a
*predicted classical shape*, and a neural encoder's deviation from it
cleanly decomposes into statistical error (the c/N part) versus
approximation/optimization deficiency (the rest) — a decomposition
scaling-law papers can never make because they lack the ceiling.

**The pattern across all six:** everything in this project reduces to
the geometry of a handful of functions in one inner-product space —
angles (identifiability), projections (efficiency), group orbits
(robustness and invariants), quotients (convergence), curvature
(local-global gaps and learning rates). That's the sense in which the
project is one mathematical object viewed from six directions, and it's
also the strongest version of the pitch: the testbed doesn't just have
known answers, it has known *geometry*, so every empirical ML question
in the plan sits on a theorem-shaped scaffold.

---

## Actionable consequences (dispositions tracked in ROADMAP)

1. **Local Whittle baseline (from §3).** Add the local Whittle estimator
   to the Stage-1.2 baseline set alongside ceilings and generic
   encoders; add Robinson (1995) and the long-memory/Whittle robustness
   literature to docs/literature/ as a mandatory neighbour family.
2. **Hunt–Stein feasibility check (from §4).** Short Stage-0 task:
   determine whether (or which part of) the (ν, ν₂, ω̃) class is an
   amenable group action; if yes, part of the rediscovery/convergence
   claim becomes provable rather than empirical, and the maximal
   invariant should be derived alongside I_eff (Stage 0.5).
3. **Hardness knob (from §2).** When the benchmark is packaged, expose
   task difficulty as the computed principal angle between target and
   nuisance score subspaces (function of ω̃, k-window) — an analytic
   difficulty rating no other benchmark can offer.
4. **Curvature curve (from §5).** Report the I_eff-vs-floor gap as a
   function of U in experiment 01's outputs — it's free to compute there
   and is the local→global robustness transition in one figure.
5. **Second-order scaling prediction (from §6).** If add-on A1 runs,
   preregister the c/N classical-shape fit so the
   statistical-vs-optimization decomposition is a declared analysis, not
   post-hoc.
