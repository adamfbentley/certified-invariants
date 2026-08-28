# Overlap memo — Robinson (1995) local Whittle

Read 2026-08-28: P. M. Robinson, "Gaussian semiparametric estimation of
long range dependence", *Ann. Statist.* 23(5) 1630–1661 (1995). Full
32-page IMS/JSTOR scan of the article. Suggested earlier by Künsch
(1987) without properties; this paper is the consistency and CLT.

## Estimator

Model: \(f(\lambda)\sim G\lambda^{1-2H}\) as \(\lambda\to 0+\), \(H\in(0,1)\).
The estimate minimises a discrete local Gaussian/Whittle objective
\(Q(G,H)\) on the first \(m\) Fourier frequencies \(\lambda_j=2\pi j/n\),
with \(m\to\infty\) slower than \(n\) (Assumption A4: \(1/m+m/n\to 0\)).
Closed-form concentrated criterion \(R(H)\). Not defined in closed
form in \(H\).

Theorem 1 (A1–A4): \(\hat H\to_p H_0\). No Gaussianity; square-integrable
martingale-difference innovations. Theorem 2 (A1'–A4'):
\(\sqrt{m}(\hat H-H_0)\to_d N(0,1/4)\). Fourth moments and a rate on
\(m\) (upper bound involving a smoothness exponent \(\beta\)). More
efficient than Geweke–Porter–Hudak / log-periodogram regression;
less efficient than a correctly specified parametric Whittle estimate
(\(m^{1/2}\) vs \(n^{1/2}\)). High-frequency misspecification of a
global parametric model can make \(\hat H\) inconsistent; that is the
point of the local band.

## What CI inherits

The testbed's \(\alpha\) is a low-frequency spectral slope in a Gaussian
sequence model. Local Whittle is the mandatory classical baseline
(Stage 1.2), not a competitor. The correction-to-scaling term
\(b(k/k_{\mathrm{ref}})^\omega\) is extra structure away from the pure
power law: too-large \(m\) will treat it as bias. That robustness
question is the later Andrews–Guggenberger / local-polynomial-Whittle
line (still UNREAD). Hand any \(H\leftrightarrow\alpha\) dictionary to
CI certificates; do not invent one here.

## What would be a false novelty claim

Do not write that CI introduces a new memory estimator, a new local
Whittle theory, or a first semiparametric estimate of a scaling
exponent. Cite Robinson (1995) as imported machinery. Künsch (1987)
owns the suggestion of the estimator; Robinson owns the properties.

Status: **READ** (full article; method, Theorems 1–2, Monte Carlo
section identified).
