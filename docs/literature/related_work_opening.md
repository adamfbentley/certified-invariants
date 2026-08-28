# Related-work opening (workshop / short methods note)

Draft 2026-08-28, literature Pass 3. Binding: `docs/SCIENTIFIC_CONTRIBUTION_MAP.md`
claim boundaries, `notes/WORKSHOP_CLAIM_MAP.md` permitted sentence 2,
`docs/METHODOLOGY.md` rules 7–8. No priority or first-ceiling language.
TopoFisher stays in paragraph 1.

---

TopoFisher already learns low-dimensional summaries on controlled
Gaussian random fields by maximising local Gaussian Fisher information
and reports the fraction of known full-field Fisher those summaries
retain (Park et al., arXiv 2605.07720). That occupies the
exact-ceiling learned-summary slot on GRFs. This note grades a
narrower object: nuisance-adjusted information for a declared
log-spectrum shift, estimated from a frozen representation by
cross-fitted conditional scores, with unclipped invalidity gates and
paired Le Cam floors. We do not claim priority on an exact-ceiling
representation benchmark.

Learned Fisher-optimal summaries are an occupied method line.
Information maximising neural networks train on simulations to
maximise the Fisher information of the summaries (Charnock, Lavaux
and Wandelt 2018, arXiv 1802.03537); in a Gaussian-variance example
they recover a known sufficient statistic and saturate a known Fisher
value. That is average-case fiducial Fisher, not a nuisance-adjusted
certificate under a declared physical class. The closest
score-geometry neighbour is nuisance-hardened compression (Alsing and
Wandelt 2019, arXiv 1903.01473): summaries
\(\bar t_\theta = t_\theta - F_{\theta\eta} F_{\eta\eta}^{-1} t_\eta\),
the Laplace-approximate score of the nuisance-marginalised likelihood,
with nuisances drawn from a prior inside the simulator. That
projection is imported semiparametric machinery used here as a
**certificate** for frozen features against exact
\(I_{\mathrm{eff},X}\), not as a new efficiency theorem, and it is
prior-marginalisation rather than worst-case evaluation over a nested
parametric class.

On this testbed, \(\alpha\)-estimation is memory-parameter estimation
in a Gaussian sequence model, so the classical local-Whittle estimator
(Robinson 1995) is the mandatory semiparametric baseline rather than a
competitor. It is consistent without Gaussianity and
\(\sqrt{m}\)-asymptotically \(N(0,1/4)\) under a slowly vanishing
low-frequency band; a global parametric Whittle fit is inconsistent
if the high-frequency shape is wrong. The correction-to-scaling
nuisance is exactly that extra shape. Nonlocal floors sit in the
Donoho–Liu modulus geometry: for linear functionals on convex
classes, the minimax rate is the Hellinger modulus
\(\omega(n^{-1/2})\), comparable to the hardest two-point testing
subproblem (Donoho and Liu 1991). Those rates are imported. The note
reports exact raw-field KL/Le Cam floors as the corresponding ledger,
not as new theory.

---

Paragraph 1 cites `docs/literature/overlap_2605.07720.md`.
Paragraph 2 cites `overlap_1802.03537.md` and `overlap_1903.01473.md`
(both READ, full text).
Paragraph 3 cites `overlap_robinson_1995.md` (READ, Theorems 1–2) and
`overlap_donoho_liu_1991.md` (READ, method/theorems).
No priority language. Binding performance sentences live in
`notes/WORKSHOP_CLAIM_MAP.md` and stay out of related work.
