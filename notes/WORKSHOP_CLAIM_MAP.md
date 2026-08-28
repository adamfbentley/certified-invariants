# Workshop-note claim map

CI certificates, 2026-08-28 NZST. Source tree: `C:\Users\adamf\Desktop\certified-invariants` (`main` `6ace135`). Binding docs: `docs/SCIENTIFIC_CONTRIBUTION_MAP.md`, `docs/ESTIMANDS.md`, `docs/METHODOLOGY.md` rules 3/7/8, `docs/CERTIFICATE_TIERS.md`. Numbers from `results/06,11,16–25` reports/JSON. Not a literature pass; no priority language.

Every performance number below is `q = I_eff,T / I_eff,X` (or an analytic lower bound on that ratio). `q>1` is a bug. TopoFisher (arXiv 2605.07720) occupies exact-ceiling GRF summaries against **total** Fisher; this note does not claim broad exact-ceiling priority.

---

## Frozen Experiment 25 estimand

**Name.** Analytically supervised two-stage 3D translation of the Exp 22 population answer key.

**Task.** `BenchmarkTask("fixed-omega-1-B-0.25")`: `omega=1` fixed, correction bound `B=0.25`. Target `alpha`; nuisances `(a0, b)`. Omega is a task coordinate, not a free parameter (`docs/ESTIMANDS.md` §1; Davies trap).

**Representation.** Rank-3 spectral-power encoder. Evaluation grid: 25 cells, `alpha in {0.35,0.425,0.5,0.575,0.65}` by `b in {-0.25,-0.125,0,0.125,0.25}`. Certificate: `analytic_linear_score_certificate` → `q_lower`.

**What is inside the estimand (all required).** From `experiments/25_centered_two_timescale_simulation.py` and `results/25_centered_two_timescale_simulation.json`:

1. Stage 1 is **population**, not simulation: 1500 Adam steps on the exact 25-cell smooth-worst objective `0.01 * logsumexp(-q/0.01)` (the Exp 22 object). Init is pooled SVD of whitened scores plus 0.01 noise.
2. **Exact point-wise analytic centering in the forward pass:** `encode(fields) - encoder(mean_feature)` with `mean_feature = ratio-1`.
3. Zero-bias `Linear(3,1)` heads, zero-init; 300-step frozen-encoder head burn-in, then 300 joint steps.
4. Population smooth-max **q-loss retained during the joint simulation stage**.
5. Simulation heads target the **normalized efficient (nuisance-adjusted alpha) score**.

JSON `supervision_scope`: `"analytic centering and robust objective plus simulated efficient scores"`.
JSON `conditioning`: `"exact point-wise representation centering; zero-bias heads"`.
JSON `claim_boundary`: `"not simulation-only; analytic centering and robust supervision are required"`.
JSON `disposition`: `"centered_two_timescale_translation_succeeds"`. Overall **PASS** (`results/25_report.md`).

**Reported q (this estimand only).** Mean final worst `q_lower` `0.998651`; minimum `0.998587`; seed CV `0.000058`. All nine gates G-25-1..9 pass, including joint efficient-score MSE `0.000481–0.000598` vs oracle `0.000336–0.000360`.

**What this estimand is not.**

- Not a simulation-only encoder. Analytic centering and robust q-loss are part of training.
- Not a close of F-18. F-18 is the **simulation trainer** on the same rectangle (`results/18_report.md`: min `q_lower` `0.380109`, CV `0.250`; `FAILURE_LEDGER.md` `resolved_as_training_objective_failure`). A resolved failure is not rewritten as a pass.
- Not a global maximin proof. Exp 22 `maximin_status` remains `numerical_candidate_not_global_proof`.
- Not a shared-omega encoder. Sharing across omega is a different estimand and reopens the nonregular boundary.

**Sibling estimands (do not merge).**

| ID | Estimand | Outcome | Min worst q |
|---|---|---|---|
| 18 | Simulation-trained 3D, no analytic centering, no population q-loss as the live objective | FAIL (F-18) | 0.380109 |
| 19-6D / 19-9D | Same trainer, preregistered `{6,9}`; no 7D/8D | 6D FAIL / 9D PASS | 0.760167 / 0.854947 |
| 21 | Pooled exact-score SVD oracle (not trained) | PASS as oracle | 3D 0.760324; 6D 0.999998 |
| 22 | Population smooth-max subspace, no simulation | PASS, numerical candidate | 3D 0.998022 |
| 23 | Two-stage; analytic robust q-loss + simulated **full 3-score** heads | FAIL G-23-5 (MSE), all q-gates pass | 0.985615 |
| 24 | Two-stage; analytic robust q-loss + simulated **efficient-score** heads; no analytic centering | FAIL G-24-6/7 (MSE), all q-gates pass | 0.989694 |
| 25 | Two-stage; analytic centering **and** robust q-loss + simulated efficient-score heads | PASS | 0.998587 |

23 and 24 failed **score-MSE translation**, not information. Their q-gates (`q≥0.98`, PSD, degradation `≤0.02`, CV `<1%`) passed. Do not quote 23/24 mean q `~0.99` as a simulation success, and do not quote them as F-18 closes.

A later simulation-only 3D protocol (no analytic centering in the forward pass, no population q-loss during sim) is a **new estimand**. Certificates will sign it before it is run. Until then F-18 stands.

---

## Permitted sentences

Workshop/short methods note. Cite the file in parentheses. Do not upgrade these to journal-priority claims. Literature owns prose; these are the allowed mathematical claims.

1. "We grade a frozen representation `T` by the nuisance-adjusted fraction `q_T = I_eff,T / I_eff,X`, with `I_eff` the Schur complement of the score Gram matrix for target `alpha`." (`docs/ESTIMANDS.md` §2)

2. "TopoFisher already grades learned summaries on controlled Gaussian random fields against known total Fisher; we use a narrower combination of a declared log-spectrum shift, Schur-complemented conditional-score certificates, unclipped invalidity gates, and paired Le Cam floors." (`docs/SCIENTIFIC_CONTRIBUTION_MAP.md` Positioning; `docs/literature/overlap_2605.07720.md`)

3. "On this testbed, generic score-directed CNNs retain only a few percent of exact effective information: local `q = 0.0501 ± 0.0147` at `(alpha=0.5, a0=0, b=0.1, omega=1)`, and tiered 25/25 means about 2.0–6.5% across five omega cells." (`results/06_report.md`, `results/11_report.md`)

4. "Uniform Tier-1 certification of that generic sweep failed (F-08); the 25/25 scorecard is a **tiered** protocol, not a uniform cheap-certificate success." (`results/08_report.md`, `results/11_report.md`)

5. "An exact-score positive control recovers `q=1` with all 95% intervals covering exact `I_eff`; point estimates slightly above one are finite-sample overshoots, not extra information." (`results/12_report.md`; `docs/METHODOLOGY.md` rule 3)

6. "A physics-aligned spectral-power encoder recovers the known local score subspace: analytic linear-readout lower bound `min q ≥ 0.99983` across 25 omega/seed fiducial runs, worst sufficient-subspace angle `1.09°`." (`results/16_report.md`)

7. "One 3D spectral-power encoder is robust across the correction interval `b ∈ [-0.25,0.25]` at fixed `alpha` and `omega` (analytic min `q` lower bound `0.99256`, including held-out half-steps)." (`results/17_report.md`)

8. "The original simulation trainer does not find a robust 3D encoder on the `alpha × b` rectangle: min analytic `q` lower bound `0.38011` (F-18). The same trainer fails at 6D (`0.76017`) and passes at preregistered 9D (`0.85495`). We do not claim that nine dimensions are intrinsically required, and we do not report 7D/8D." (`results/18_report.md`, `results/19_report.md`)

9. "That failure is an optimization gap, not a representation-capacity limit: a direct population smooth-max objective produces 3D candidates with worst-cell `q ≥ 0.99802` across five starts (`maximin_status: numerical_candidate_not_global_proof`)." (`results/22_report.md`, `results/22_population_maximin_subspace.json`)

10. "Experiment 25 translates that population answer key into a two-stage 3D encoder that matches the population worst-`q` bar (min `0.99859`, mean `0.99865`) **under analytic point-wise centering and retained population q-loss**. This is not a simulation-only result and does not close F-18." (`results/25_report.md`, JSON `claim_boundary`)

11. "Experiments 23 and 24 kept `q ≥ 0.98` but failed their score-MSE translation gates (G-23-5; G-24-6/7). High `q` under retained analytic robust loss is not evidence that stochastic heads read the efficient score from simulated fields." (`results/23_*.json`, `24_*.json`)

12. "Local information, Bayes risk, and minimax/Le Cam floors are three ledgers; we do not convert a local `q` into a global risk claim." (`docs/ESTIMANDS.md` §§2–4)

## Forbidden sentences

Do not write these, or close paraphrases, in the note. Each is retired by a named source.

1. "This is the first exact-ceiling learned-summary (or GRF representation) benchmark." — TopoFisher; contribution map "Not permitted"; METHODOLOGY rule 7.

2. "We report a new information-theoretic result / new semiparametric efficiency theory." — imported BKRW / Neyman orthogonality; METHODOLOGY §7.

3. "Learned `q>1` shows extra information beyond the full field." — DPI + METHODOLOGY rule 3. Apparent overshoots are leakage or estimator failure (F-13 stands for spectral-power Tier-1 point overshoots).

4. "Generic CNNs are uniformly Tier-1 reliable across omega." — F-08.

5. "Learned generic-CNN `q` tracks analytic principal-angle hardness." — Spearman `ρ=0.40` in `results/08_report.md` / `11_report.md`; no hardness-tracking claim.

6. "Nine dimensions are required to represent the rectangle." — Exp 22 3D population `q ≥ 0.99802`; Exp 19 9D is a **trainer** pass, not a capacity theorem. 7D/8D were never run.

7. "We prove the 3D subspace is globally maximin-optimal." — Exp 22 `numerical_candidate_not_global_proof`. The DPI gap bound below is not that proof.

8. "The local fiducial spectral encoder is globally sufficient." — contribution map; Exp 16 is point-specific.

9. "A single encoder is robust to free omega." — deferred; changes the estimand; Davies/nonregular at `b=0`.

10. "Experiment 25 (or 23/24) closes F-18 / closes the simulation-only 3D rectangle." — different estimand; JSON `claim_boundary` on all three.

11. "Mean `q ≈ 0.99` in Experiments 23–24 is a simulation-training success." — those runs failed their MSE gates; analytic robust loss was on throughout.

12. "Local fiducial `q ≥ 0.99983` (Exp 16) and rectangle `q = 0.38` (Exp 18) describe the same encoder." — do not merge.

13. Any sentence that quotes a Bayes RMSE, Le Cam headroom `1.967×`, or width-summary diagnostic as a representation-information fraction. Those are other ledgers (`results/01*`, `02*`; certificates retired at 02c/02d, F-05).

14. Priority / "first to" / "unlike all prior work" before literature Pass 3 is logged. Pass 2 already forbade it.

---

## Optional optimality-gap metric (Exp 22 3D candidate)

Not a global maximin proof. Grid `Θ` is the same 25-cell `alpha × b` rectangle at `omega=1`, `B=0.25`. For a 3D linear subspace `A`,

```text
q_min(A) := min_{θ in Θ} q_lower(A; θ)
q*_3     := sup_{dim A = 3} inf_{θ in Θ} q(A; θ)
```

Data-processing (`docs/ESTIMANDS.md` §2) gives `q*_3 ≤ 1`. Experiment 22 produces a numerical candidate `A_22` with

```text
q_min(A_22) = 0.9980218421335282
```

(`results/22_population_maximin_subspace.json` `dimension_summaries[0].minimum_final_worst_q`; five starts, `maximin_status: numerical_candidate_not_global_proof`).

**DPI gap (permitted).**

```text
Δ_DPI(A) := 1 - q_min(A)
Δ_DPI(A_22) = 0.001978157866471819
```

Because `0 ≤ q*_3 - q_min(A_22) ≤ 1 - q_min(A_22)`, this is a **certified upper bound on the unknown maximin gap** of this candidate, not a proof that `A_22` attains `q*_3`. Permitted sentence:

> "A five-start population smooth-max produces a 3D linear candidate whose worst-cell `q` is at least `0.99802`; by data-processing the unknown 3D maximin value on this grid lies in `[0.99802, 1]`, so the candidate's optimality gap is at most `1.98 × 10^{-3}`. This is not a global maximin theorem."

Forbidden upgrades: "certified near-global maximin", "we prove 3D optimality", "the subspace is the maximin encoder". Contribution-map next-science item 2 (a global or certified near-global maximin result beyond multi-start numerics) remains open. `Δ_DPI` does not close it.

**Not the same metric (keep labeled if used at all).**

```text
Γ_train := q_min(A_22) - q_min(A_18) ≈ 0.61791
Γ_SVD3  := q_min(A_22) - q_min(A_SVD3) ≈ 0.23770
```

`Γ_train` is the F-18 **training** gap (population vs simulation trainer). `Γ_SVD3` shows pooled SVD (Exp 21 3D min `0.760324`) is not the maximin 3D subspace. Neither is an optimality certificate for `A_22`.

6D population `q_min = 0.9999977491459349` so `Δ_DPI` at 6D is `~2.25 × 10^{-6}`; that still does not prove global 6D maximin, only that the DPI remainder is smaller.

---

## Sign-off for the simulation-only protocol

A true simulation-only 3D close of F-18 is a new estimand. Certificates will sign a preregistered protocol only if it excludes (i) analytic centering in the forward pass and (ii) population q-loss during simulation, and if it does not rewrite F-18 as a pass regardless of outcome. 7D/8D retuning and shared-omega encoders remain out of scope.

