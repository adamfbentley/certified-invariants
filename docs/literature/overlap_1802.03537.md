# Overlap memo — IMNN (arXiv:1802.03537)

Read 2026-08-28: full text of Charnock, Lavaux & Wandelt,
"Automatic physical inference with information maximising neural
networks", *Phys. Rev. D* **97**, 083004 (2018); arXiv 1802.03537v3.
PDF: https://arxiv.org/pdf/1802.03537

## What it does

IMNNs train a neural network on forward simulations to produce a
small number of nonlinear summaries that maximise the determinant of
the Fisher information of those summaries, estimated from a fiducial
simulation set plus finite-difference score simulations. Downstream
inference is PMC-ABC on the learned summaries. In a Gaussian-variance
toy problem with known sufficient statistic they report that Fisher
saturates near the known value \(F=5\) (a training-set fluctuation
of \(5.15\pm 0.39\) is reported *above* the analytic bound, with no
halt/reject protocol) and that the network output is a one-to-one
function of the sufficient statistic, so ABC recovers the exact
posterior. Unknown noise variance is drawn from a prior (prior-averaging,
not an \(I_{\mathrm{eff}}\) split). Further examples: noisy variance, Lyman-\(\alpha\)
forest, LISA-like waveforms (nonlinear summaries avoid a MOPED alias
peak).

## Occupied neighbour, not a claim collision on the live object

IMNN occupies **average-case Fisher maximisation of learned
summaries**. It is the method ancestor of TopoFisher's learned-summary
line. It does **not** occupy Certified Invariants' live object:

1. Fisher is the **total** Fisher of the summaries at a fiducial, not
   a Schur-complemented effective information for a target with
   declared nuisances.
2. There is no nested, physics-derived parametric ambiguity class and
   no worst-case (minimax) training or evaluation.
3. There is no frozen-representation certificate via cross-fitted
   conditional scores, no DPI/PSD/estimator-agreement invalidity
   gates, and no pairing with exact raw-field KL/Le Cam floors.
4. The Gaussian-variance \(F=5\) saturation is a known-likelihood toy,
   not a controlled GRF representation benchmark. TopoFisher remains
   the closer exact-ceiling/GRF predecessor.

## Quotes to cite

- Abstract: networks are trained "to find non-linear functionals of
  data that maximise Fisher information".
- Conclusions: IMNNs "can replace both steps" of heuristic-then-score
  compression by taking raw data to nonlinear, likelihood-free
  summaries directly from simulations.
- Cramér–Rao "limits the second moment of any estimator, but does not
  limit the shape of the confidence regions."
- Point estimates of \(F\) slightly above the analytic bound are treated
  as simulation variance, not as leakage (contrast: CI METHODOLOGY rule 3).

## Out-positioning (no priority language)

Cite IMNN as the occupied learned-summary / Fisher-maximisation
method. Say the present note grades a different estimand:
nuisance-adjusted \(q_T = I_{\mathrm{eff},T}/I_{\mathrm{eff},X}\)
under a declared log-spectrum shift. Do not write that CI is the
first Fisher-optimal summary network.

Status: **READ** (full text).
