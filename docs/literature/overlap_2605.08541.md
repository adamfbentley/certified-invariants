# Overlap memo — scaling-law identifiability (arXiv:2605.08541)

Read 2026-07-11: main text (abstract through conclusions/references), with the
formal appendices sampled through their referenced statements.

## What the paper establishes

The paper studies multivariate LLM scaling-law regression. Fixed
tokens-per-parameter designs put model size and token count on one ray; when
their fitted exponents are close, Jacobian columns become nearly proportional.
The Gauss-Newton condition number scales as the inverse square of the exponent
gap, coefficient confidence intervals inflate, and extrapolation away from the
training ray becomes unreliable. Multiple token-per-parameter rays restore
identifiability; the paper derives a diversity threshold and validates the
design empirically.

## Contact and non-contact

The ID was not mis-transcribed: "scaling-law identifiability" is a fair short
description, although the application is LLM loss extrapolation. Its geometric
message is relevant to this project: narrow correction-exponent coverage makes
target and nuisance score directions nearly collinear, so conditioning and
principal angle must be reported and a one-cell success cannot support a
uniform claim.

It does not learn representations, estimate information retained by an
encoder, define a structured physical ambiguity class, or provide conditional-
score certificates/minimax floors. There is no claim collision. It is best
cited as experimental-design and identifiability motivation, particularly for
the cross-omega grid.

## Disposition

Mandatory reading debt discharged. No repositioning is required from this
paper alone. Its design warning strengthens the decision to retain the failed
omega cells and to prohibit tuning separately by exponent.

Source: https://arxiv.org/abs/2605.08541
