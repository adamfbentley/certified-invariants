"""Worst-case (Le Cam) floors — the adversarial grading machinery.

PORT STATUS: not ported. Sources: legacy/floor_source.py (scalar Level-0
confusion gap / floor), legacy/multivariate_floor_source.py (K-channel).

Stage-0 experiment 01 (the headroom computation) is the first consumer and
will drive the port. Design requirement carried from the parent project
(exp81 anomaly 7): Level-0 and Level-2/3 floors MUST use a single
field-level adversary class (nu, nu2, omega_tilde) projected onto each
observable, so the classes are nested and data-processing ordering is
guaranteed. The parent's published headroom numbers are NOT citable for
this reason.

Invariant checks required on every optimization (docs/METHODOLOGY.md #4):
monotonicity in the class bound U; nesting (richer class => larger
confusion gap); warm-starting from nested solutions on violation.

DESIGN ADDITION (2026-07-08, ROADMAP Stage 0.5): this module (or a
companion ceilings module) also hosts the PARTIAL-INFORMATION CEILING —
the semiparametric effective Fisher information
    I_eff = I_aa - I_an @ inv(I_nn) @ I_na
for alpha with the (nu, nu2, omega_tilde) class as nuisance tangent
space, closed-form in the Gaussian family, plus the efficient
(Neyman-orthogonalized) score function. I_eff is the exact local
adversarial ceiling (pairs with, does not replace, the non-local Le Cam
floors); the efficient score is the analytic answer key for what a
minimax-trained encoder should converge to (Stage 1.3 rediscovery).
Standing invariant (extends METHODOLOGY #3): no encoder's certified
information under the class may exceed I_eff — violation = bug.
Ordering/consistency checks between I_eff and floor outputs must be
preregistered before either appears in a claim.
"""
