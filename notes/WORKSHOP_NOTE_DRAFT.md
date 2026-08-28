# Workshop note draft: nuisance-adjusted certificates under a declared spectral shift

Status: literature draft, 2026-08-28. Tree: `C:\Users\adamf\Desktop\certified-invariants` (`main` `6ace135`). Binding: `notes/WORKSHOP_CLAIM_MAP.md`, `docs/SCIENTIFIC_CONTRIBUTION_MAP.md`, `docs/ESTIMANDS.md`, `docs/METHODOLOGY.md` rules 3/7/8. Related work from Pass 3 (`docs/literature/related_work_opening.md` and overlap memos). Every performance number is \(q = I_{\mathrm{eff},T}/I_{\mathrm{eff},X}\) or an analytic lower bound on that ratio. \(q>1\) is a bug. This file does **not** flip `external_publication_ready`.

Not a journal-priority paper. Not a first-ceiling claim versus TopoFisher. Experiment 25 is analytically supervised and does not close F-18.

---

## Abstract

We grade a frozen representation \(T\) by the nuisance-adjusted fraction \(q_T = I_{\mathrm{eff},T}/I_{\mathrm{eff},X}\), with \(I_{\mathrm{eff}}\) the Schur complement of the score Gram matrix for target \(\alpha\) (`docs/ESTIMANDS.md` §2). TopoFisher already grades learned summaries on controlled Gaussian random fields against known total Fisher; we use a narrower combination of a declared log-spectrum shift, Schur-complemented conditional-score certificates, unclipped invalidity gates, and paired Le Cam floors (`docs/SCIENTIFIC_CONTRIBUTION_MAP.md`; `docs/literature/overlap_2605.07720.md`). On a Gaussian sequence-model testbed, generic score-directed CNNs retain only a few percent of exact effective information. A physics-aligned spectral-power encoder recovers the local score subspace. One 3D encoder is robust in the correction coefficient \(b\) at fixed \(\alpha\) and \(\omega\). The original simulation trainer fails to find a robust 3D encoder on the \(\alpha\times b\) rectangle (F-18). A population smooth-max produces a 3D candidate with worst-cell \(q\ge 0.99802\). Experiment 25 matches that bar under analytic point-wise centering and retained population \(q\)-loss; it is not a simulation-only result and does not close F-18.

## 1. Estimand

The testbed is a Gaussian sequence model with log-spectrum
\[
\log S(k)=a_0-(1+2\alpha)\log k+b\,(k/k_{\mathrm{ref}})^\omega.
\]
The target is \(\alpha\); log-amplitude \(a_0\) and the correction coefficient \(b\) are nuisances. Omega is a task coordinate, not a free parameter (`docs/ESTIMANDS.md` §1). We do not share one encoder across \(\omega\).

We grade a frozen representation \(T\) by the nuisance-adjusted fraction \(q_T = I_{\mathrm{eff},T}/I_{\mathrm{eff},X}\), with \(I_{\mathrm{eff}}\) the Schur complement of the score Gram matrix for target \(\alpha\) (`docs/ESTIMANDS.md` §2). Apparent values above one are treated as leakage or estimator failure, not extra information (`docs/METHODOLOGY.md` rule 3). Local information, Bayes risk, and minimax/Le Cam floors are three ledgers; we do not convert a local \(q\) into a global risk claim (`docs/ESTIMANDS.md` §§2–4).

## 2. Related work

TopoFisher already learns low-dimensional summaries on controlled Gaussian random fields by maximising local Gaussian Fisher information and reports the fraction of known full-field Fisher those summaries retain (Park et al., arXiv 2605.07720). That occupies the exact-ceiling learned-summary slot on GRFs. This note grades a narrower object: nuisance-adjusted information for a declared log-spectrum shift, estimated from a frozen representation by cross-fitted conditional scores, with unclipped invalidity gates and paired Le Cam floors. We do not claim priority on an exact-ceiling representation benchmark (`docs/literature/overlap_2605.07720.md`).

Learned Fisher-optimal summaries are an occupied method line. Information maximising neural networks train on simulations to maximise the Fisher information of the summaries (Charnock, Lavaux and Wandelt 2018, *Phys. Rev. D* **97**, 083004, arXiv 1802.03537); in a Gaussian-variance example they recover a known sufficient statistic and saturate a known Fisher value. That is average-case fiducial Fisher, not a nuisance-adjusted certificate under a declared physical class (`docs/literature/overlap_1802.03537.md`). The closest score-geometry neighbour is nuisance-hardened compression (Alsing and Wandelt 2019, *MNRAS* **488**, 5093–5103, arXiv 1903.01473): summaries
\[
\bar t_\theta = t_\theta - F_{\theta\eta} F_{\eta\eta}^{-1} t_\eta,
\]
the Laplace-approximate score of the nuisance-marginalised likelihood, with nuisances drawn from a prior inside the simulator (their Eq. 11). That projection is imported semiparametric machinery, already composed with IMNN in that paper. We use a related object as a **certificate** for frozen features against exact \(I_{\mathrm{eff},X}\), not as a new efficiency theorem, and it is prior-marginalisation rather than worst-case evaluation over a nested parametric class (`docs/literature/overlap_1903.01473.md`).

On this testbed, \(\alpha\)-estimation is memory-parameter estimation in a Gaussian sequence model, so the classical local-Whittle estimator (Robinson 1995) is the mandatory semiparametric baseline rather than a competitor. It is consistent without Gaussianity and \(\sqrt{m}\)-asymptotically \(N(0,1/4)\) under a slowly vanishing low-frequency band; a global parametric Whittle fit is inconsistent if the high-frequency shape is wrong. The correction-to-scaling nuisance is exactly that extra shape (`docs/literature/overlap_robinson_1995.md`). Nonlocal floors sit in the Donoho–Liu modulus geometry: for linear functionals on convex classes, the minimax rate is the Hellinger modulus \(\omega(n^{-1/2})\), comparable to the hardest two-point testing subproblem (Donoho and Liu 1991). Those rates are imported. The note reports exact raw-field KL/Le Cam floors as the corresponding ledger, not as new theory (`docs/literature/overlap_donoho_liu_1991.md`).

## 3. Results

On this testbed, generic score-directed CNNs retain only a few percent of exact effective information: local \(q = 0.0501 \pm 0.0147\) at \((\alpha=0.5, a_0=0, b=0.1, \omega=1)\), and tiered 25/25 means about 2.0–6.5% across five omega cells (`results/06_report.md`, `results/11_report.md`). Uniform Tier-1 certification of that generic sweep failed (F-08); the 25/25 scorecard is a **tiered** protocol, not a uniform cheap-certificate success (`results/08_report.md`, `results/11_report.md`).

An exact-score positive control recovers \(q=1\) with all 95% intervals covering exact \(I_{\mathrm{eff}}\); point estimates slightly above one are finite-sample overshoots, not extra information (`results/12_report.md`; `docs/METHODOLOGY.md` rule 3).

A physics-aligned spectral-power encoder recovers the known local score subspace: analytic linear-readout lower bound \(\min q \ge 0.99983\) across 25 omega/seed fiducial runs, worst sufficient-subspace angle \(1.09^\circ\) (`results/16_report.md`). That fiducial encoder is not the rectangle encoder of F-18.

One 3D spectral-power encoder is robust across the correction interval \(b \in [-0.25,0.25]\) at fixed \(\alpha\) and \(\omega\) (analytic min \(q\) lower bound \(0.99256\), including held-out half-steps) (`results/17_report.md`).

The original simulation trainer does not find a robust 3D encoder on the \(\alpha \times b\) rectangle: min analytic \(q\) lower bound \(0.38011\) (F-18). The same trainer fails at 6D (\(0.76017\)) and passes at preregistered 9D (\(0.85495\)). We do not claim that nine dimensions are intrinsically required, and we do not report 7D/8D (`results/18_report.md`, `results/19_report.md`). F-18 stays a failure.

That failure is an optimization gap, not a representation-capacity limit: a direct population smooth-max objective produces 3D candidates with worst-cell \(q \ge 0.99802\) across five starts (`maximin_status: numerical_candidate_not_global_proof`) (`results/22_report.md`, `results/22_population_maximin_subspace.json`). A five-start population smooth-max produces a 3D linear candidate whose worst-cell \(q\) is at least \(0.99802\); by data-processing the unknown 3D maximin value on this grid lies in \([0.99802, 1]\), so the candidate's optimality gap is at most \(1.98 \times 10^{-3}\). This is not a global maximin theorem (`notes/WORKSHOP_CLAIM_MAP.md`).

Experiment 25 translates that population answer key into a two-stage 3D encoder that matches the population worst-\(q\) bar (min \(0.99859\), mean \(0.99865\)) **under analytic point-wise centering and retained population \(q\)-loss**. This is not a simulation-only result and does not close F-18 (`results/25_report.md`, JSON `claim_boundary`). Experiments 23 and 24 kept \(q \ge 0.98\) but failed their score-MSE translation gates (G-23-5; G-24-6/7). High \(q\) under retained analytic robust loss is not evidence that stochastic heads read the efficient score from simulated fields (`results/23_*.json`, `24_*.json`).

## 4. What this note does not claim

We do not claim a first exact-ceiling learned-summary or GRF representation benchmark. We do not report new semiparametric efficiency theory. We do not treat \(q>1\) as extra information. We do not claim uniform Tier-1 reliability of the generic CNN sweep, hardness-tracking of generic \(q\) by principal angle, that nine dimensions are required, a global maximin proof, global sufficiency of the local fiducial spectral encoder, or robustness to free \(\omega\). We do not merge the Exp 16 fiducial encoder with the Exp 18 rectangle trainer. We do not call Experiments 23–25 a simulation-only close of F-18. A true simulation-only 3D close of F-18 is a new estimand; it is not this note.

## 5. Outlook

Certificates will sign a preregistered simulation-only protocol only if it bans analytic centering in the forward pass and population \(q\)-loss during simulation, and if it does not rewrite F-18 as a pass. 7D/8D retuning and shared-\(\omega\) encoders remain out of scope. CoS owns `external_publication_ready`.
