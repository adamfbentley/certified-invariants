# Overlap memo — arXiv 2601.22751 (MSN-PINN) vs certified-invariants

Read 2026-07-08 (full main text + experimental appendices I–M; proof
appendices B–H skimmed — standard M-estimation and Müntz-system algebra).
Paper: N'guessan & Kim, *"Discovering Scaling Exponents with
Physics-Informed Müntz–Szász Networks"* (2026-01-30). Companion
architecture paper: arXiv 2512.22222 (N'guessan, 2025).

## What they do

Ansatz u(x) = Σ c_k x^{μ_k} with trainable exponents μ_k, fit to (a) noisy
samples of a deterministic function, or (b) PDE residual + boundary-condition
losses (PINN mode), plus a constraint loss (e.g. |c_k|sin²(μ_k ω)) encoding
known BC quantization. Results: single-exponent recovery 1–5% error under
iid Gaussian noise σ ≤ 0.05; Kondrat'ev corner exponent 2/3 to 0.009%;
40-config wedge benchmark 100% success. Theory: (i) algebraic identifiability
of exponents of an exactly-representable power-law sum (Thm 4.4); (ii) local
M-estimation stability O(σ/(c_min Δ² √N)) with a Rayleigh-style separation
condition Δ ≥ ~0.1 (Thm 4.5); Fisher information appears only as the local
curvature (conditioning) of their least-squares loss.

## Exact nature of the overlap

**Scoping note (what this memo grades against).** This project's claims
are RQ1–3: a minimax training objective over a declared structured
nuisance class, exact-ceiling certification of learned representations,
rediscovery of known optimal observables, and symbolic distillation.
Exponent recovery per se is NOT a claim of this repo — α-estimation is the
inherited *task inside the testbed*, and "recovering exponents from data"
is the parent (universality-discovery) project's territory. The overlap
must therefore be assessed twice: against this repo's claims, and — for
the ledger — against the parent pathway this repo was seeded from.

**Against this project's claims: no contact on any of the four axes.**

1. **No representation learning.** MSN is a K-term parametric curve fit,
   not an encoder; there is no notion of information extracted by a
   learned feature, no ceiling, no fraction-of-ceiling grading. RQ2 (the
   Bayes-vs-minimax gap in representation space) has no analogue in their
   framework.
2. **No nuisance class, no minimax (RQ1).** Their robustness is iid noise
   ≤ 5%, average-case. Nothing adversarial, nothing structured. Appendix
   I.7 is the key finding for us: MSN **fails under logarithmic
   corrections** — discovered exponents become "meaningless" when the
   truth is x^α log x. Structured corrections to scaling (the testbed's
   ν₂/ω̃ class) are exactly the regime where their method breaks and
   carries no certificate. This is *motivating* evidence, not competing
   evidence: even exponent-explicit architectures are uncertified against
   structured nuisances.
3. **No rediscovery/distillation claim (RQ3).** Their exponents are
   explicit by construction (an ansatz), not discovered inside a generic
   encoder and then distilled. The Binder-cumulant-style question — does
   optimality force a network to re-invent a known observable — is not
   posed.
4. **Bound type.** Their guarantees are order-of-magnitude local
   M-estimation bounds with unspecified constants; this project's
   certificates are exact closed-form Fisher ceilings and computed
   worst-case floors. Their separation condition is a deterministic
   cousin of the floor machinery (Gram-matrix conditioning vs exact
   KL/Le Cam confusion gaps between field distributions) — a rhyme worth
   one sentence of related work, not a collision.

**Against the parent pathway (recorded for completeness):** the contact
point is data-model-deep and still weak. They fit exponents of a
*deterministic* function (or PDE solution) under bounded iid noise; the
testbed's α is a *distributional* parameter of a Gaussian field ensemble —
MSN cannot ingest a fractional-EW sample without a hand-crafted
deterministic summary, at which point it is curve-fitting the Level-0
observable, which the testbed already treats analytically. Any residual
priority concern here belongs to the parent repo's ledger, not this one.

## Risks to manage (in order)

1. **Positioning (low–moderate).** The risk is borrowed rhetoric, not
   claims: this repo's motivation sections inherit "exponents are the
   prize" framing from the parent, and a careless sentence like "no neural
   method recovers scaling exponents with guarantees" would now be false.
   Required framing: MSN-PINN does deterministic exponent recovery with
   algebraic identifiability; this project certifies *representations*
   against exact ceilings under a *declared structured nuisance class* —
   different object, different guarantee. Avoid priority language around
   "exponent identifiability" generally; the novelty claim stays on
   structured minimax + exact-ceiling certification, where they are
   silent.
2. **Baseline obligation (real, and an opportunity).** A reviewer will ask
   why the summary-level encoder is a generic MLP when a trainable
   power-law basis exists. An MSN head on the summary ladder is a natural
   Stage-1 baseline (and plausibly a strong one in the benign regime).
   Cheap to add; recommend listing it in the Stage-1.2 architecture set.
3. **Trajectory watch (low, Stage 3 horizon).** If the MSN line extends to
   stochastic scaling laws or log-modified bases (flagged as future work in
   L.2), it approaches the discovery space. Watch N'guessan follow-ups;
   re-check at Stage 3 entry.

## Verdict for the ledger

No repositioning of Stages 0–2 required. Cite in two places: related work
(deterministic-exponent-recovery line, alongside SINDy/AI-Feynman, which
they themselves out-position for fixed candidate exponents) and motivation
(their I.7 log-correction failure as evidence that exponent-explicit
architectures still lack robustness certificates against structured
corrections). Add MSN summary-head baseline to Stage 1.2 candidate list.
Reading debt for this paper: DISCHARGED. The second mandatory read
(2605.08541) was subsequently verified and discharged on 2026-07-11; see its
overlap memo.
