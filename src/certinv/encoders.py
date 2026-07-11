"""Baseline encoders and ceiling-relative evaluation.

PORT STATUS: shim over legacy/estimators_source.py (exp81b): summary MLP,
raw-field CNN, and the FIM-ratio evaluation that produced the inherited
baselines (CNN 1.15x raw ceiling; MLP 1.50x summary ceiling — benign
regime, average case; see docs/LINEAGE.md for their exact status).

Methodology rule #6 applies: each encoder is graded against ITS OWN
appropriate ceiling (summary-level vs raw-field). Getting this wrong
produced a false gate failure in the parent project (exp81 anomaly 8).

The project's novel additions land here:
    - minimax (DRO) training loop against the declared nuisance class
      (Stage 1.1 spec first; preregistered stability gates before running)
    - worst-case EVALUATION of any fixed encoder via floors.py (fallback
      deliverable if min-max training cannot be stabilized)

Stage 1.2 architecture candidate list (2026-07-08): summary MLP, raw-field
CNN (inherited), plus an MSN-style trainable power-law summary head as a
baseline (docs/literature/overlap_2601.22751.md — arXiv 2512.22222 line).
Minimax-regime rediscovery target: the Stage-0.5 efficient score
(floors.py docstring). Add-on hooks (ROADMAP "Add-on experiments",
non-blocking): frozen pretrained encoders + linear probe (A2); objective
comparison SSL/contrastive vs supervised vs minimax on fixed encoders
(A3); fraction-of-ceiling scaling curves over the grid (A1).
"""
