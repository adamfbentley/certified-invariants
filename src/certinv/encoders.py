"""Baseline encoders and ceiling-relative evaluation.

PORT STATUS: shim over legacy/estimators_source.py (exp81b): summary MLP,
raw-field CNN, and the FIM-ratio evaluation that produced the inherited
baselines (CNN 1.15x raw ceiling; MLP 1.50x summary ceiling — benign
regime, average case; see docs/LINEAGE.md for their exact status).

Methodology rule #6 applies: each encoder is graded against ITS OWN
appropriate ceiling (summary-level vs raw-field). Getting this wrong
produced a false gate failure in the parent project (exp81 anomaly 8).

Thesis additions land here:
    - minimax (DRO) training loop against the declared nuisance class
      (Stage 1.1 spec first; preregistered stability gates before running)
    - worst-case EVALUATION of any fixed encoder via floors.py (fallback
      deliverable if min-max training cannot be stabilized)
"""
