# Lineage — what transferred from universality-discovery, and what did not

Parent repo: `C:\Users\adamf\Desktop\pp\universality-discovery` (branch exp81).
Extraction date: 2026-07-08. Verbatim copies live in `legacy/` and are
provenance-frozen: never edit them; port into `src/certinv/` with tests.

## Transferred as CODE (verbatim in legacy/)

| legacy file | parent source | what it is | port target |
|---|---|---|---|
| `testbed_source.py` | `experiments/81_fractional_ew_testbed.py` | fractional-EW Gaussian field family: exact sampling (verified gate G-B1), analytic W², exact KL and Fisher information (G-B3, rel. err 1.7e-10), Level-0/2/3 floor computations | `certinv/testbed.py`, `certinv/ceilings.py` |
| `estimators_source.py` | `experiments/81b_estimators.py` | summary-MLP and raw-field CNN baselines + FIM-ratio evaluation (G-B5) | `certinv/encoders.py` |
| `floor_source.py` | `experiments/77_minimax_floor.py` | Le Cam two-point confusion-gap / floor machinery (worst-case value of a declared nuisance class) | `certinv/floors.py` |
| `multivariate_floor_source.py` | `experiments/81c_multivariate_floor.py` | K-channel floors (shared vs private corrections, correlated noise) | `certinv/floors.py` (Stage 0) |
| `baseline_results_exp81.json` | `results_exp81_hierarchy/estimators.json` | the 1.15× / 1.50× baseline numbers to reproduce | reference for experiment 00 |
| `testbed_gates_exp81.json` | `results_exp81_hierarchy/gates_task1.json` | original gate outputs (spectrum, slope, KL) | reference for tests/ |

## Transferred as RESULTS (citable, with status)

- **CNN = 1.15× raw-field Fisher ceiling; summary MLP = 1.50× its own
  summary-level ceiling** (exp81 G-B5). Status: proof of concept. Benign
  regime (ν₂=0), average-case, no adversarial class, small unoptimized
  models, each model compared to its OWN appropriate ceiling (exp81 report
  anomaly 8). These are baselines to reproduce, not contributions.
- **Verified literature gap** (parent `ml_paper/LITERATURE_AUDIT.md` Item 7,
  2026-07-04): learned-summary work (IMNN; neural sufficient statistics;
  Alsing–Wandelt nuisance-hardening; OASIS) softens nuisances under a
  sampled prior; strict minimax training against a declared structured
  class was NOT-FOUND. Cite and out-position; re-verify at project start.

## Transferred as MOTIVATION (evidence is physics-specific; the lesson is not)

- exp62–75: generic finite-size features fail to recover universality
  structure (local purity 0.84, quotient ARI ≈ 0); single-run high scores
  can be protocol artifacts. Use as the "why features fail" introduction.
- exp81 anomaly 7: the parent's Level-0 vs Level-2/3 headroom comparison
  used NON-NESTED adversary classes and is therefore not citable as
  headroom. Fixing this (single field-level adversary, projected per
  observable) is Stage 0's entry-gate computation.

## Transferred as METHOD

Preregistered immutable gates; hash-committed blind phases; executor/
reviewer separation; invariant-based optimizer checks (nesting, monotonicity,
warm-starts); ceilings as leakage detectors; "no novelty language without a
logged literature pass." See docs/METHODOLOGY.md.

## Explicitly NOT transferred

The parent project's headline results and claims: identifiability floors for
FSS, identified sets, honest A–K confidence intervals, the E_N modulus lemma,
the ridge findings, all physics claims and the philosophical framings. Those
belong to the physics manuscript. Nothing in this repo may cite them as its
own results. The A–K CI construction (85b/85c, incl. the amplitude-invariance
bug history) is documented in the parent repo if ever needed.

## Known debts inherited

- Two mandatory near-neighbour papers. STATUS 2026-07-11: arXiv
  2601.22751 (Müntz–Szász networks) READ and DISCHARGED — no contact with
  this project's claims; see docs/literature/overlap_2601.22751.md.
  arXiv 2605.08541 ("scaling-law identifiability via Jacobian geometry")
  READ and DISCHARGED — the recorded ID was correct; the application is LLM
  scaling laws and the relevant contact is Jacobian identifiability. See
  docs/literature/overlap_2605.08541.md. The later TopoFisher audit forced a
  separate material repositioning; see overlap_2605.07720.md.
- The exp81 headroom flaw (above) — Stage 0.
- Literature gap re-verification (audit was 2026-07-04, web-grade).
