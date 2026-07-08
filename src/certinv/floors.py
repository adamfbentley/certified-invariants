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
"""
