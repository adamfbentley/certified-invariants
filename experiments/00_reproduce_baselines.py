"""Experiment 00 — baseline reproduction (the Semester-1 correctness gate).

PREREGISTERED GATES (immutable once this file is committed; see
docs/METHODOLOGY.md #1):

  G-00-1 (spectrum):  sampled ensemble spectrum matches L*S(k); max
                      per-band relative error < 3x the MC standard error.
                      [parent reference: exp81 G-B1, 4.4% vs SEM 1.6%]
  G-00-2 (slope):     nu2=0 ladder recovers alpha=(z-1)/2; asymptotic
                      design-ladder slope within 1e-3 of target at all
                      three z values used in the parent gate.
  G-00-3 (KL/FIM):    analytic KL matches empirical log-likelihood-ratio
                      within 3 SEM; FIM finite-difference relative error
                      < 1e-6.
  G-00-4 (baselines): retrained summary MLP and raw-field CNN reach
                      FIM-ratios within 10% of the inherited values
                      (legacy/baseline_results_exp81.json: CNN 1.15x raw
                      ceiling, MLP 1.50x summary ceiling), each model
                      graded against ITS OWN ceiling.

FAILURE HANDLING: a failed gate stands in results/00_report.md. Diagnose in
"Post-hoc notes"; corrected criteria go in experiment 00b, preregistered.

Nothing in this repo proceeds until 00 passes: this experiment is
simultaneously the correctness check of the extraction and the proof that
the testbed runs independently of the parent repository.

STATUS: skeleton — implement after porting begins (Stage 0.1, docs/ROADMAP.md).
"""

# Implementation plan (fill in during Stage 0.1):
# 1. mod = certinv.testbed.load_legacy()
# 2. Port + run the parent gate functions (gate_b1/gate_b2/gate_b3) here,
#    writing results/00_gates.json with the same fields as
#    legacy/testbed_gates_exp81.json for direct comparison.
# 3. Retrain baselines via legacy estimators (seeded); write
#    results/00_baselines.json; compare to legacy/baseline_results_exp81.json.
# 4. Emit results/00_report.md with the gate ledger (findings only).

if __name__ == "__main__":
    raise SystemExit(
        "Experiment 00 is a preregistered skeleton. Implement per the plan "
        "above (Stage 0.1) before running."
    )
