# certified-invariants

**Certified representation learning: grading learned features against exact
information ceilings, and discovering physical invariants with proofs of
their information content.**

Masters research project (VUW AI) — Adam Bentley. Seeded by, and now
independent of, the `universality-discovery` physics project.

## The idea in three sentences

Representation learning has no answer key: nobody can say what fraction of
the available information a learned feature actually extracts, because in
real domains the total is unknowable. This project works inside a family of
exactly solvable synthetic physical fields where the total IS known — in
closed form — so every encoder gets a verified score against the true
ceiling, and anything that beats the ceiling is automatically a leakage
detector. On that foundation: train encoders that are worst-case robust
against a *structured, physically meaningful* nuisance class (DRO with
meaning), test whether they re-invent the observables physicists hand-crafted
over a century (the Binder cumulant), and distill them symbolically into
closed-form invariants a human can read.

## Honest status (2026-07-08)

- **In hand (inherited, see docs/LINEAGE.md):** the exact testbed
  (`legacy/testbed_source.py`, gate-verified), one proof-of-concept result
  (CNN at 1.15× the raw-field Fisher ceiling, benign regime — a baseline,
  NOT a contribution), the worst-case floor machinery, a verified literature
  gap (strict minimax summary learning is unoccupied), and a research
  process (preregistered gates, blinding) with a track record.
- **Not in hand (the thesis):** the minimax training objective and its
  stable optimization; every certificate in the adversarial regime; the
  rediscovery, convergence, and distillation experiments; the Stage-0
  headroom computation that gates the whole pathway.
- **Zero novel results exist in this repo yet.** The parent project's
  headline results (identifiability floors, identified sets, honest CIs)
  are physics/statistics results and do not transfer.

## Structure

```
legacy/       verbatim source + result JSONs from universality-discovery (provenance frozen; do not edit)
src/certinv/  the clean package (ported incrementally from legacy/, gate by gate)
experiments/  numbered, preregistered; 00 = baseline reproduction (Semester-1 gate)
docs/         ROADMAP (stages+gates), LINEAGE (what transferred), METHODOLOGY (process rules), PROPOSAL
tests/        ported verification gates (pytest)
results/      experiment outputs (JSON; committed)
```

## Rules of the road

1. Nothing in `legacy/` is trusted until re-verified by a ported gate in `tests/`.
2. Gates are preregistered and immutable; failures stand in the ledger.
3. Every performance claim is a fraction of a computed ceiling, or it isn't made.
4. Priority/novelty language requires a logged literature pass first.
5. Scope contract: Stages 0–2 (docs/ROADMAP.md) are the Masters. Stage 2
   drops first under time pressure. Stage 3+ is the PhD.

## First milestone

`experiments/00_reproduce_baselines.py`: reproduce the exp81 testbed gates
and the 1.15×/1.50× ceiling baselines in this clean repo. Nothing else
proceeds until it passes. (This doubles as proof the extraction worked.)
