# Experiment 26 — simulation-only 3D close of F-18

Status: **preregistered, not run.** Blocked on G-26-0 (CI certificates signoff).
Successor to F-18; does not rewrite F-18.

This document is the immutable protocol for `experiments/26_simulation_only_3d_close.py`.
Gates below are frozen before any seed is trained. Post-hoc retuning is a new experiment.

## Live object

Frozen-representation certificate

```text
q = I_eff,T / I_eff,X
```

`I_eff` is the nuisance Schur complement of induced Fisher for target alpha with
nuisances `(a0, b)` at fixed omega. `T` is the frozen 3D encoder. In population,
`0 <= q <= 1`. Any `q_lower > 1` is an invalid audit event, not extra information;
the experiment FAILs. Every performance claim is a fraction of a computed ceiling.

Evaluation certificate: `analytic_linear_score_certificate` after freeze, producing
`q_lower = information_fraction_lower_bound`. Population `q` is **evaluation only**.

## What this is, and what it is not

This is a true simulation-only 3D successor to F-18. It does not rewrite Exp 18
or the F-18 ledger row, even if every gate here passes.

| Prior | Result | claim_boundary | Relation to this protocol |
|---|---|---|---|
| Exp 18 / F-18 | FAIL. min q_lower 0.380109 at (alpha=0.35, b=0.25); worst-cell seed CV 0.25005. Disposition: `three_dimensional_robust_compression_limit_detected`. G-18-1 PASS, G-18-2 FAIL, G-18-3 PASS, G-18-4 FAIL, G-18-5 FAIL. | simulation-trained shared 3D encoder on the alpha x b rectangle | Original rectangle gates are the F-18-close bar here (G-26-2..5). F-18 STAYS a failure. |
| Exp 21/22 | Population 3D min q 0.998022. `numerical_candidate_not_global_proof`. | analytic / population objective, not simulation training | Capacity exists. Do not copy the Exp-22 optimized subspace into the encoder. |
| Exp 23 | FAIL min q 0.985615. Failed G-23-5 3-score MSE. Passed q>=0.98. | not simulation-only | Two-stage: Stage-1 1500-step population smooth-max, Stage-2 sim + retained population robust q-loss. Forbidden here. |
| Exp 24 | FAIL min q 0.989694. Failed G-24-6 MSE and G-24-7 oracle gap. | not simulation-only | Same hybrid; efficient-score heads. Forbidden here. |
| Exp 25 | PASS min q 0.998587. | not simulation-only | Hybrid PLUS exact point-wise population-mean centering in the forward pass and zero-bias heads. **This is not a close of F-18.** Do not copy Exp 25 centering. Do not describe Exp 25 as simulation-only. |

## Estimand split

Training estimand: a 3D shared spectral-power encoder fitted on **simulated fields
only**. Allowed sim losses (certificates Q2 selects among these): simulated
efficient-score MSE, and/or a q-hat estimated from simulated scores and simulated
representations. Forbidden as a training loss: exact population `q` from
`q_values()` as used in Exp 23–25 Stage 2 (exact feature covariance `ratio**2` and
exact score operators on the 25-cell grid).

Evaluation estimand: after freeze, `analytic_linear_score_certificate` on the
5x5 rectangle. Population `q_lower` is not a training signal.

Do not merge these estimands.

## Task (frozen)

- `BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)`
- Do not share encoders across omega.
- Do not retune 7D/8D. Bottleneck dim frozen at 3.
- Reference: `ParameterPoint(0.5, 0.0, 0.0)`
- Training anchors: `(0.35, ±0.25)`, `(0.5, 0)`, `(0.65, ±0.25)`
- Eval grid: alpha in `{0.35, 0.425, 0.5, 0.575, 0.65}` x b in `{-0.25, -0.125, 0, 0.125, 0.25}`
- 5 seeds `{0,1,2,3,4}`
- 125 analytic evaluations; 100 held-out (20 non-anchor cells x 5 seeds)

Architecture: `build_spectral_power_system` at the reference point, bottleneck 3,
point-specific heads at the five anchors. Features remain reference-normalized
centered Fourier powers (the Exp 18 architecture). That reference-spectrum
normalization is part of the declared feature map, not Exp-25 forward-pass centering.

## Forbidden in the forward / training path

1. Analytic centering in the forward pass: no subtracting `encoder(mean_feature)`
   from `encode(fields)`; no `ratio - 1` mean-feature vectors fed to the encoder
   as a population intercept; no Exp-25 `centered_representation`.
2. Population q-loss during sim: no exact `q_values(basis, cells)` on
   `ratio**2` / exact score weights inside the training loop; no retained
   Exp-23/24/25 robust loss `0.01 * logsumexp(-q / 0.01)`.
3. Stage-1 population smooth-max: no 1500-step Exp-22 optimizer, and no copying
   an Exp-22 optimized subspace into `encoder.weight` before sim.
4. Do not rewrite F-18 as a pass in `FAILURE_LEDGER.md` if this experiment
   succeeds.

## Allowed training (simulation-only)

- Sample modes / fields at the five training anchors (`sample_modes`,
  `field_from_modes`, `score_modes`) as Exp 18 / Stage-2 of 23–25 did.
- Loss from those simulated scores and simulated representations only.
- Default sim loss: simulated efficient-score MSE (scalar heads on the
  normalized nuisance-adjusted alpha score). Certificates Q2 may instead allow
  a simulated estimate of smooth-max q from batch second moments, or either.
- Heads may have bias. Do not replace bias with exact population-mean centering.
- Budget (declared; not retuned after seeing q): 600 steps; batch 32 per
  anchor; encoder lr `1e-4`, head lr `1e-3`.
- Init: random `nn.Linear` (same class of init `build_spectral_power_system`
  used for Exp 18), **or** score-weight SVD of the pooled reference-normalized
  score operator (the Exp-22 *initialization*, not the Exp-22 *optimized*
  subspace). Which of those is allowed under simulation-only is certificates Q1.
  The script must not copy a frozen Exp-22 result file into the encoder.

## Gates (preregistered; do not execute in this draft)

Keep Exp 18's original rectangle gates as the F-18-close gates, PLUS a
separately labeled stronger population-match gate. Do not merge them into one
sentence.

| Gate | Required to call original F-18 rectangle gates closed? | Criterion |
|---|---|---|
| G-26-0 | yes (blocking before any run) | `results/26_certificates_signoff.json` exists and `signed` is true |
| G-26-1 | yes | five finite 3D simulation-only runs |
| G-26-2 | yes | all 125 analytic q_lower >= 0.80 (original F-18 bar) |
| G-26-3 | yes | all Fisher residuals PSD (`minimum_residual_eigenvalue >= -1e-8`) |
| G-26-4 | yes | all 100 held-out q_lower >= 0.80 |
| G-26-5 | yes | worst-cell seed CV < 5% (same construction as G-18-5: CV of per-seed worst q) |
| G-26-6 | **no** (optional / stronger) | min q_lower >= 0.998022 across seeds, labeled **population-bar match** |

Passing G-26-2..5 without G-26-6 closes the original F-18 rectangle gates but
is not a population-bar match. Passing G-26-6 still does not rewrite Exp 18/F-18
in the ledger.

If any q_lower > 1: invalid / audit event; experiment FAIL even if G-26-2's
0.80 bar would otherwise pass.

Overall `pass` for this experiment = G-26-0..5 all true AND no q_lower > 1.
G-26-6 is recorded separately as `population_bar_match`.

## claim_boundary

Exact string (also the script constant `CLAIM_BOUNDARY`):

```
simulation-only: no analytic centering, no population q-loss during training; success does not retire F-18's original FAIL row
```

supervision_scope:

```
simulated fields only; population q is evaluation-only via analytic_linear_score_certificate after freeze
```

Success dispositions (script):

- rectangle closed, G-26-6 fail: `simulation_only_3d_closes_f18_rectangle_gates_not_population_bar_match`
- rectangle closed, G-26-6 pass: `simulation_only_3d_closes_f18_rectangle_and_matches_population_bar`
- otherwise: `simulation_only_3d_f18_close_requires_iteration`

None of these rewrite the F-18 FAIL row.

## Artifacts (after a signed run, not produced in this draft)

- `results/26_simulation_only_seed{0..4}.json` — per-seed record
- `results/26_simulation_only_3d_close.json` — aggregate with `gates`, `pass`,
  `claim_boundary`, `disposition`, `population_bar_match`
- `results/26_report.md` — short report

## SIGNATURE block — CI certificates

Do not run until `results/26_certificates_signoff.json` has `"signed": true`
and answers the four questions. Schema:

```json
{
  "protocol": "26_simulation_only_3d_close",
  "signed": true,
  "signer": "CI certificates",
  "signature": "<non-empty>",
  "answers": {
    "Q1_svd_init_allowed": false,
    "Q2_sim_loss": "efficient_score_mse",
    "Q3_population_q_and_centering_forbidden": true,
    "Q4_g26_2_5_vs_g26_6_split_confirmed": true
  }
}
```

Questions they must sign:

1. Is score-weight SVD init allowed under simulation-only, or must init be random?
   (`Q1_svd_init_allowed`: true = pooled score-weight SVD init allowed; false =
   random Linear init only. Either way, the Exp-22 *optimized* subspace is forbidden.)
2. May the sim loss be simulated efficient-score MSE, a simulated estimate of
   smooth-max q, or either?
   (`Q2_sim_loss`: `"efficient_score_mse"` | `"simulated_smooth_max_q"` | `"either"`)
3. Confirm population q_values / exact mean-feature centering are forbidden in
   the forward/training path.
   (`Q3_population_q_and_centering_forbidden` must be true or the script still aborts.)
4. Confirm G-26-2..5 vs G-26-6 split: passing G-26-2..5 without G-26-6 closes
   the original F-18 rectangle gates but is not a population-bar match; G-26-6
   is optional/stronger; neither rewrites F-18.
   (`Q4_g26_2_5_vs_g26_6_split_confirmed` must be true or the script still aborts.)

