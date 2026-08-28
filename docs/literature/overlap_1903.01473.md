# Overlap memo — Alsing & Wandelt (arXiv:1903.01473)

Read 2026-08-28: **full text** (not abstract) of Alsing & Wandelt,
"Nuisance hardened data compression for fast likelihood-free
inference", *MNRAS* **488**, 5093–5103 (2019); arXiv 1903.01473. PDF:
https://arxiv.org/pdf/1903.01473

## What it does

Two devices for likelihood-free inference when interesting parameters
\(\theta\) come with nuisances \(\eta\):

1. Recast \(\eta\) as a latent layer in the simulator, drawn from the
   prior \(p(\eta\mid\theta)\), so density estimation of \(p(t\mid\theta)\)
   **marginalises** nuisances automatically.
2. Nuisance-hardened summaries from a quadratic (Laplace) expansion
   of the log-likelihood. Main result, their Eq. (11):
   \[
   \bar t_\theta = t_\theta - F_{\theta\eta} F_{\eta\eta}^{-1} t_\eta.
   \]
   This is the score of the approximate nuisance-marginalised
   likelihood: expected cross-Fisher \(F_{\theta\eta}\) is projected
   out, weighted by \(F_{\eta\eta}^{-1}\). They note the same
   projection appears in Zablocki & Dodelson (2016) as linear
   combinations constrained to be insensitive to the other
   parameters. IMNN summaries can be substituted for the score \(t\)
   because an IMNN also returns an estimated Fisher. The paper already
   writes the IMNN → Eq. (11) pipeline; CI must not claim that
   combination.

Validation: JLA supernovae and weak lensing with nuisance
systematics; simulation count for the interesting-parameter posterior
stays roughly independent of the number of nuisances.

## Closest score-geometry predecessor

Eq. (11) **is** the efficient-score / Neyman-orthogonal / Schur
projection. Pass 2 already flagged the abstract as a predecessor to
CI's efficient-score construction. The full text confirms it. Any
workshop sentence about "nuisance-adjusted scores" must cite this
paper. The semiparametric object is imported, not invented here
(METHODOLOGY rule 7; contribution map).

## What differs (out-position, do not claim first)

1. **Bayes vs minimax.** Nuisances are drawn from a prior and
   integrated. That is average-case marginalisation, not worst-case
   over a nested, declared parametric class.
2. **Use.** The projection is **compression** so that LFI learns an
   \(n\)-dimensional density \(p(\bar t_\theta\mid\theta)\). CI uses a
   related projection as a **certificate** for a frozen representation
   \(T\): cross-fitted regression of analytic scores on \(T\), then
   \(q_T = I_{\mathrm{eff},T}/I_{\mathrm{eff},X}\) against an exact
   full-field effective information. Different estimand.
3. **No exact ceiling, no floors, no failure gates.** Apparent
   overshoots are not treated as leakage. Ledgers are not split into
   local / Bayes / Le Cam.
4. Hardening is exact only in the Gaussian-in-parameters / linear
   model limit (their §5); otherwise it is approximate and "the only
   price is some loss of optimality".

## Quotes to cite

- Abstract: "asymptotically optimal compression from \(N\) data down
  to \(n\) summaries — one per interesting parameter — such that the
  Fisher information is (asymptotically) preserved, and such that the
  summaries are insensitive (to leading order) to the nuisance
  parameters."
- Eq. (11): \(\bar t_\theta = t_\theta - F_{\theta\eta}F_{\eta\eta}^{-1}t_\eta\).
- §4: nuisances are "effectively treated as an additional source of
  noise" via the prior.
- IMNN → Eq. (11) is already stated: "the trained imnn gives the
  compressed summaries \(t\) and the Fisher information matrix \(F\)
  as output, to which Eq. (11) can be applied directly."

Status: **READ** (full text).
