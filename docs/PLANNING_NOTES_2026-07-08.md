# Planning review — 2026-07-08

External review pass (Claude-assisted) over goals, connections, and gaps.
Each finding below records WHERE it was implemented, so this doc is an
index, not a second source of truth. Nothing here alters preregistered
gate criteria; experiment 00's G-00-1..4 are untouched.

## Findings and dispositions

1. **Partial-information ceiling (highest-value addition).** The local
   worst-case-over-nuisance object is classical semiparametrics: effective
   Fisher information I_eff and the efficient (Neyman-orthogonalized)
   score, both closed-form in the Gaussian family. Gives (a) an exact
   adversarial-regime ceiling to pair with the non-sharp Le Cam floors,
   (b) an analytic answer key for what the minimax encoder should converge
   to (extends rediscovery into the adversarial regime), (c) a standing
   no-encoder-above-I_eff invariant.
   → ROADMAP Stage 0.5; src/certinv/floors.py docstring; PROPOSAL_v1
   positioning; docs/literature/README.md §7. Priority-language caution
   recorded (imported machinery — same discipline as the parent's retired
   "first minimax bound" claim).

2. **Encoder-FIM estimator was a single point of failure with no gate.**
   Every certified claim is a ratio with an estimated numerator; the
   parent caught a KDE self-inclusion bias in this exact machinery.
   → experiments/00a_fim_estimator_gate.py (preregistered: analytic
   recovery, null/no-leakage, nested-pair sanity), blocking G-00-4 only.
   Includes the uncertainty protocol U-1..U-3 (mean ± SEM over seeds;
   MARGINAL status convention) binding all later FIM-ratio gates —
   declared before any of them runs.

3. **Missed neighbours: the tractable-ground-truth genre.** sbibm, MI
   benchmarks with known ground truth, identifiable representation
   learning (iVAE/nonlinear ICA). None grades encoders against ceilings,
   but the genre must be out-positioned by name.
   → docs/literature/README.md §8 + gap-status update; PROPOSAL_v1
   positioning; LOG.md addendum.

4. **Stage 2 strengthened from correlational to absolute.** Primary
   metric is now alignment to the KNOWN sufficient coordinates (unique to
   this testbed), pairwise CKA demoted to literature-comparable secondary.
   Power analysis required at Stage 1.1 spec time (Stage 2 reuses Stage 1
   runs, so ensemble size cannot be patched later). 2026 PRH-critique
   papers adopted as the positioning frame.
   → ROADMAP Stage 2 design requirements.

5. **Distillation route was underplanned.** PySR cannot ingest a raw-field
   CNN directly. Route decision (summary-space only / Cranmer
   sparsify-then-regress / output-vs-functional-library regression) must
   be preregistered per encoder class before any distillation run.
   → ROADMAP Stage 1.3.

6. **Cheap high-leverage add-ons** (reuse Stage-1 grid; non-blocking;
   drop first): A1 information-extraction scaling curves against an exact
   ceiling; A2 frozen foundation encoders + linear probe ("what fraction
   of the physics does a foundation model see"); A3 grading training
   objectives (SSL vs supervised vs minimax). Plus the packaging note:
   public-benchmark release is the main path to outsized impact.
   → ROADMAP "Add-on experiments" section; encoders.py hooks.

7. **Compute budget was missing.** GPU-hour estimate per Stage-1 grid
   cell, total cost, and max affordable ensemble must be recorded before
   the Stage 1.1 spec freezes; if the affordable ensemble cannot meet the
   Stage-2 power requirement, descope Stage 2 immediately.
   → ROADMAP "Compute budget" section (blocking, to be filled).

8. **MSN baseline** (from overlap memo): trainable power-law summary head
   added to the Stage-1.2 architecture candidate list.
   → ROADMAP Stage 1.2; encoders.py.

9. **Reading-debt bookkeeping.** Both mandatory papers were discharged by
   2026-07-11. The 2605.08541 ID was correct: its relevance is Jacobian
   identifiability in scaling-law design. The later TopoFisher read materially
   narrowed the benchmark positioning.
   → LINEAGE.md debts; ROADMAP Stage 0.4; literature overlap memos.

## Deliberately NOT done

- No edits to preregistered gate criteria (G-00-1..4) or to legacy/.
- G-00-4's optimistic 10% band was NOT loosened: the uncertainty protocol
  (00a U-1..3) governs how a borderline result is recorded, and a failure
  stands in the ledger per methodology #1 — preregistering a softer 00b
  band now would be relabeling in advance. If G-00-4 fails, diagnose in
  post-hoc notes and preregister corrected criteria into 00b then.
- No pivot of direction: the core plan (certify → minimax → rediscover →
  distill → converge) survives review; the changes above sharpen targets
  and reduce silent-failure risk rather than redirect.

## Late addition (same day): the score-geometry note

A structural reasoning pass (docs/SCORE_GEOMETRY.md) reframed the project
as the geometry of a few log-spectral derivative functions in one
inner-product space, yielding five dispositions: local Whittle baseline
(→ ROADMAP Stage 1.2), Hunt–Stein feasibility + principal-angle hardness
knob (→ ROADMAP Stage 0.5 companion tasks), I_eff-vs-floor curvature
curve (→ experiment 01 additional output), c/N preregistered fit
(→ add-on A1), and a new literature family (→ literature README §7b,
LOG addendum 2 — unverified, hypothesis-grade).

## Late addition 2 (same day): verification + extension pass

Two subagents attacked the score-geometry note: a numerical
falsification agent (script: docs/checks/score_geometry_checks.py) and
an adversarial theory referee. Outcome in docs/SCORE_GEOMETRY_II.md:
core geometry (Fisher=Gram, Schur=projection, ω̃-collinearity, Whittle
shape) verified to near machine precision; Hunt–Stein claim withdrawn
(not a group action); Pinsker framing replaced by the functional-minimax
canon; RG dictionary demoted to conjecture-with-crossover (the testbed's
correction is IR-growing, i.e. relevant-type); thermodynamic identity
corrected (natural parameter −1/S, specific-heat-type response); new
headline deliverable adopted (exact minimax weight-curve family w*(k;U)
vs learned profiles → ROADMAP Stage 1.2); NEW BLOCKING TRAP: Davies
boundary — ω̃ unidentified at ν₂=0 (→ ROADMAP Stage 0.5 (iii);
experiment 01 conventions).

## Late addition 3 (same day): external review (GPT) — verdicts and actions

An independent GPT review was checked claim-by-claim against source:

1. Stand-in sign flip — CONFIRMED (simulator correction is k^(+ω̃),
   IR-vanishing). Geometry recomputed on the true family
   (docs/checks/score_geometry_checks_v2.py): hardness knob survives;
   L-scaling verdict inverts (improves with L); the referee's
   "relevant-type crossover" verdict withdrawn for the actual testbed.
2. Chart dependence of ∂_α — CONFIRMED (457.34 vs 269.40; legacy
   convention documented, not silent) but RESOLVED: I_eff is
   chart-invariant once ω̃ is in the nuisance set (the α-direction
   difference is 2·g_ω̃ ∈ nuisance span; machine-precision check).
   Naive I_αα is the fragile object → chart rule in ROADMAP 0.7a.
3. Estimand mixing in inherited ratios — CONFIRMED (prior-averaged RMSE
   vs local 1/√I at representative point; delta-method summary
   reference). Three-ledger rule adopted (ROADMAP 0.7b); README updated.
4. Conditional-score identity — ADOPTED as the certificate; experiment
   00a redesigned around cross-fitted score regression (pre-run, pre-
   commit revision, documented in-file).
5. Le Cam conversion constants / endpoint clipping — CONFIRMED in
   source ("floor err ≥ da/4" vs raw RMSE-vs-Δα comparisons); floor
   reporting requirements adopted (ROADMAP 0.7c).
6. Representation/estimator conflation — ACCEPTED; encoder/head split
   rule adopted (ROADMAP 0.7d).
7. Convergence not forced by optimality — AGREED (matches trap T5);
   Stage-2 requires induced-score-subspace comparison, quotienting,
   bottleneck constraints, multi-θ₀.
8. Ambiguity-class physical validation — ADOPTED (ROADMAP 0.7f).
Scope: Binder/Ising/PRH/foundation/KPZ remain staged (not deleted);
first-paper core = efficient-score + minimax-curve rediscovery in the
Gaussian family, consistent with GPT's recommendation.
New reference to verify: arXiv 2310.20657 (structured ambiguity sets,
DRO) → literature LOG.
Also noted: experiment-00 gates prove extraction integrity (same frozen
implementation), not independent validation — the port in src/certinv
plus 00a constitute the independent layer.

## Open items carried

- Fill compute budget (blocking, before Stage 1.1 spec).
- Resolve the 2605.08541 reference.
- Stage-2 power analysis numbers (with the compute budget).
- Packaging-scope decision at the Stage-1 deliverable point.
