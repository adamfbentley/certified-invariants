# Overlap memo — Donoho & Liu (1991), Geometrizing rates II

Read 2026-08-28: Donoho, D. L. and Liu, R. C. (1991), "Geometrizing
rates of convergence, II", *Ann. Statist.* 19(2) 633–667.
Author reprint (scanned IMS pages):
https://web.stanford.edu/dept/statistics/cgi-bin/donoho/wp-content/uploads/2018/08/GeoII.pdf
OCR of pp. 633–638 (introduction, modulus, testing affinity, lower
bound, binary-search estimator). Not every nonlinear example in §§5–6.

## Core construction

Let \(T(F)\) be a functional on a class \(\mathbf{F}\). The Hellinger
modulus of continuity is
\[
\omega(\varepsilon)=\sup\{|T(F_1)-T(F_0)|: H(F_1,F_0)\le\varepsilon,\; F_i\in\mathbf{F}\}.
\]
[GR I] already showed that no estimator can converge uniformly faster
than \(\omega(n^{-1/2})\). This paper is the attainability result: if
\(T\) is linear and \(\mathbf{F}\) is convex, and \(\omega\) is Hölder
with exponent \(r\), the minimax rate is \(\omega(n^{-1/2})\) for
well-behaved loss. Equivalently, the difficulty of the full composite
testing problem \(H_0: T(F)\le t\) vs \(H_1: T(F)\ge t+\Delta\) is
comparable to the **hardest two-point subproblem**. Testing affinity
is Le Cam's \(\pi(P,Q)\). A testing-derived quantity \(\Delta_*(n,\alpha)\)
is nearly the best testing lower bound (within a factor 2); a
binary-search estimator built from minimax tests nearly attains it.
The modulus bound need not be attainable for quadratic functionals
(Ritov–Bickel; Ibragimov–Nemirovskii–Has'minskii).

## What CI inherits vs what would be a false novelty claim

Imported machinery for the **minimax / nonlocal-floor ledger**. CI's
exact raw-field KL and Le Cam floors are the finite-sample, parametric
analogue of "worst-case risk is governed by a modulus / hardest
two-point problem". Cite Donoho–Liu for that geometry. Do **not**
write that CI proves a new modulus theorem, a new minimax rate, or
"certified near-global maximin" for the Exp 22 3D candidate. The
optional DPI gap in `notes/WORKSHOP_CLAIM_MAP.md` is a data-processing
upper bound on an unknown maximin gap, not this theorem.

Status: **READ** (method + main theorems, OCR of author reprint).
Project Euclid HTML was not required.
