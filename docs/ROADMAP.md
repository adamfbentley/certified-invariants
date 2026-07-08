# Roadmap — stages, gates, kill criteria

Scope contract: **Stages 0–2 are the Masters.** Under time pressure Stage 2
drops to future work FIRST; Stage 1 alone is a complete thesis. Stage 3–4
are the PhD trajectory and appear in proposals only as hypotheses.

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
   the discovery pathway is starved — pivot the thesis to the certified-
   benchmark project and record the pivot here. If ≥ 2×, the headroom
   figure becomes the proposal's key figure.
4. Read the two mandatory near-neighbour papers (LINEAGE.md, debts);
   write one-page overlap memos into docs/.

## Stage 1 — Rediscovery where truth is known (months 3–8)

1. Formalise the minimax objective: min over encoders, max over the
   declared nuisance class (the irrelevant-operator family), of estimation
   risk for the target. Written spec + preregistered training-stability
   gates BEFORE any training run.
2. Train encoders under (a) benign, (b) prior-marginalised (Bayes),
   (c) worst-case (minimax/DRO) regimes. Grade all against exact ceilings;
   measure the Bayes-vs-minimax gap in representation space.
   DELIVERABLE: workshop paper ("certified feature learning with an exact
   answer key"). GATE: best encoder within 20% of its ceiling in the
   benign regime (else architecture iteration before proceeding).
3. Symbolic distillation (GP / PySR) of trained encoders; test recovery of
   the analytically known sufficient statistics. Add the 2D Ising case;
   test Binder-cumulant rediscovery.
   GATE: distilled form provably equivalent to the known optimum where one
   exists. KILL: if distillation cannot recover KNOWN forms from
   near-ceiling encoders, the interpretability leg dies — publish that
   negative; continue with certified but uninterpretable encoders.

## Stage 2 — Convergence: the objectivity experiment (months 8–12, thesis core)

Ensembles across architectures/seeds/objectives; representational alignment
(e.g. CKA) as a function of proximity to ceiling. Question: does approaching
optimality force convergence to the known sufficient coordinates — the
provable case of the Platonic Representation Hypothesis? Analysis layer over
Stage 1 ensembles; no new infrastructure. Either outcome is a result.

## Stage 3 — Discovery where truth is unknown (PhD year 1 / thesis stretch)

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

## Stage 4 — Physics contact (PhD)

Large-L verification of any discovered invariant with an MC collaborator.

## Standing kill criteria

- Stage 0.3 headroom < 2× → pivot to certified-benchmark thesis.
- Near-neighbour reads reveal direct overlap → reposition before any
  training run; log the repositioning here.
- Min-max training unstabilisable after budgeted effort (4 weeks) →
  fall back to prior-marginalised training + worst-case EVALUATION
  (still novel as a certificate, weaker as a method).
