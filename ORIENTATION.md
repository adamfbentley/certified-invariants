# Orientation — read this first

**Stale as of 2026-08-28.** Live scientific status is `README.md`,
`docs/ROADMAP.md` (execution ledger through Experiment 25), and
`results/FAILURE_LEDGER.md`. Experiments 02-25 have run. Binder/PRH remain
deferred.

Plain-language guide to what this repo is, where it came from, and where
everything lives. Written 2026-07-08. If you only read one doc, read this.

## What this project is, in one paragraph

A small artificial universe (a family of synthetic physical fields) where
the laws are known perfectly — how much information the data contains
about each physical parameter is computable in closed form. That makes it
the one arena where the question "did the machine learning model actually
learn the physics?" has a numerical answer instead of an opinion. On that
foundation the project: (1) grades neural encoders against exact
information ceilings, (2) trains them to be robust against *physically
meaningful* distractions (corrections to scaling — not abstract noise
balls), (3) tests whether near-optimal networks re-invent the observables
physicists hand-crafted over a century (e.g. the Binder cumulant), and
(4) tests whether all near-optimal networks converge on the same internal
representation.

## Where it came from

The parent repo (`universality-discovery`) asked a physics question — can
ML features recover universality classes from data? — and answered no
(~80 experiments; generic features provably failed). Fighting
self-deception in that project forced the construction of an exactly
solvable testbed (its exp81). The physics results stayed with the physics
paper. The testbed was more interesting than the question it was built
for; this repo is that testbed extracted, with a new question attached.
The parent was a physics question ML tools failed at; this is an ML
question a physics-built instrument makes answerable. Full transfer
accounting: docs/LINEAGE.md.

## The plan in four beats (details: docs/ROADMAP.md)

1. **Port and verify** the testbed here; nothing is trusted until the
   preregistered gates pass (experiment 00; instrument check 00a).
2. **Headroom** (experiment 01): is there enough room for encoders to
   beat simple summaries? Go/no-go gate — if no, the project pivots to
   the certified-benchmark track, by prior agreement with itself.
3. **Train and grade** encoders (naive / Bayes / worst-case-robust)
   against exact ceilings; distill what they learned into formulas.
4. **Convergence**: do all near-optimal encoders learn the same thing?

## Current status

- **Zero results.** Repo created 2026-07-08. `legacy/` holds frozen
  parent code and reference numbers, untrusted until re-verified.
- `src/certinv/` is mostly shims/docstrings; the port happens gate by
  gate. Experiments 00/00a are preregistered skeletons.

## Map of the repo

- `README.md` — the pitch and the rules of the road.
- `ORIENTATION.md` — this file.
- `legacy/` — verbatim parent code + reference JSONs. NEVER edit.
- `src/certinv/` — the clean package (port target).
- `experiments/` — numbered, preregistered; criteria are immutable once
  committed; failures stand in the ledger.
- `tests/` — verification gates as pytest.
- `results/` — experiment outputs (committed).
- `docs/ROADMAP.md` — stages, gates, kill criteria, add-ons, budget.
- `docs/METHODOLOGY.md` — binding process rules (preregistration,
  ceilings-as-leakage-detectors, executor/reviewer separation...).
- `docs/PROPOSAL_v1.md` — the supervisor pitch (Part C: VUW shortlist).
- `docs/LINEAGE.md` — exactly what transferred from the parent.
- `docs/literature/` — annotated paper index + logged search passes.
- `docs/SCORE_GEOMETRY.md` + `_II.md` — the mathematical picture: every
  parameter is an "arrow" over frequencies; information = lengths/angles;
  learnable physics = the component of the target arrow nothing else can
  imitate. Part II contains verified checks AND corrections to Part I —
  read II before citing I. Checks script: docs/checks/.
- `docs/PLANNING_NOTES_2026-07-08.md` — index of planning decisions.

## Provenance note

Parts of the docs (literature maps, geometry notes, planning reviews)
were produced in AI-assisted sessions (Claude), including subagent
numerical/theory checks. Everything from those sessions is labeled with
its epistemic status; citations are UNREAD until a human reads them;
~1/3 of the initial geometric claims required correction under checking
— treat unverified notes with that prior. Nothing AI-generated counts as
a result; results come only from preregistered experiments in
`experiments/` with outputs in `results/`.

## The three sentences to say at a whiteboard

The testbed knows exactly how much physics is in the data, so every
encoder gets a true score. Robust training here means robustness against
distractions a physicist would recognize. The open questions are whether
optimization actually reaches the known optimum, whether it re-invents
the physicist's observables on the way, and whether every network that
gets close learns the same thing.
