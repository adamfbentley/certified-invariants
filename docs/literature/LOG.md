# Literature pass log

Methodology rule 7 requires queries + dates + not-found statements before
any priority/novelty language. This log records web passes. A pass with
UNREAD papers supports a *map*, not a novelty claim.

## Pass 1 — 2026-07-08 (Claude-assisted web search, breadth-first)

Queries run:

1. "minimax worst-case neural summary statistics nuisance parameters learned compression inference"
2. "arXiv 2601.22751 Müntz–Szász networks exponent identifiability"
3. "arXiv 2605.08541 scaling law identifiability"
4. "distributionally robust representation learning structured ambiguity set 2025 2026"
5. "Platonic Representation Hypothesis convergence follow-up evidence 2025 2026"
6. "symbolic distillation neural network rediscover order parameter Binder cumulant machine learning phase transition"
7. "information maximizing neural networks IMNN Charnock Fisher information learned summaries arxiv"
8. "OASIS observation-aware simulation-based inference summary statistics arxiv"
9. "exactly solvable benchmark representation learning exact Fisher information ceiling ground truth sufficient statistics evaluation"
10. "robust simulation-based inference model misspecification worst-case summary statistics adversarial 2026"
11. "Cranmer discovering symbolic models deep learning inductive biases PySR AI Feynman symbolic regression arxiv"

NOT-FOUND statements (as of this pass, subject to READ verification):

- Strict minimax (worst-case-over-declared-class) training of neural
  summaries/encoders against a parametric, physically structured nuisance
  class: not found. Nearest: nuisance-hardened compression (1903.01473),
  INFERNO (1806.04743), misspecification-robust SBI (2503.12315 line).
- Representation-learning benchmark with closed-form exact information
  ceilings used to grade encoders: not found. Nearest: Fisher-information
  metrics for representations (APSIPA 2025), IMNN-line Fisher maximisation.

Discrepancy found: LINEAGE.md's "arXiv 2605.08541 (scaling-law
identifiability)" resolves to an LLM scaling-law extrapolation paper
("Tokens-per-Parameter Coverage..."). Verify intended ID.

## Addendum 3 — 2026-07-08 (external review pointer)

External review (GPT) supplied one reference to verify and add if real:
arXiv 2310.20657 (Chaouach, Oomen & Boskos — structured ambiguity sets
in DRO). If verified, it weakens any claim that "structured ambiguity
sets" is novel *terminology* (the novelty claim must rest on the
physics-derived parametric class + exact certificates, as already
stated). UNVERIFIED — do not cite until checked.

## Addendum 2 — 2026-07-08 (structural reasoning, no new search)

README §7b added from the score-geometry reasoning session
(docs/SCORE_GEOMETRY.md): Gaussian-sequence-model identity of the
testbed, local Whittle (Robinson 1995) as classical baseline,
Pinsker/adaptation theory, Hunt–Stein invariance. All from model
knowledge — no queries run; every reference must be verified on read
before citation. This addendum records a *hypothesis about the
literature*, not a pass over it.

## Addendum — 2026-07-08 (planning review, no new search)

Two neighbour families added to README.md from domain knowledge rather
than from the Pass-1 queries (IDs verified pre-cutoff; re-verify on read):
§7 semiparametric efficiency (BKRW; DML 1608.00060) as imported machinery
for the partial-information ceiling, and §8 the tractable-ground-truth
genre (sbibm 2101.04653; MI benchmark 2306.11078; iVAE 1907.04809) as
out-positioning targets. NOT-FOUND statement unchanged; the §8 entries
grade inference algorithms, functional estimators, or latent recovery —
none grades encoders against exact information ceilings.

Limitations of this pass: search-engine coverage only; no systematic
Semantic Scholar / Google Scholar sweep; papers not read; queries in
English only. Do not cite this pass as a completed literature audit.

## Pass 2 — 2026-07-11 (post-Experiment-08 release audit)

Primary-source queries run:

1. `site:arxiv.org "exact Fisher information" learned representation encoder benchmark`
2. `site:arxiv.org minimax neural summary statistics nuisance parameters structured ambiguity representation learning`
3. exact arXiv lookup `2605.08541`
4. exact arXiv lookup `2310.20657`
5. targeted read of TopoFisher `2605.07720`

Read/verification actions:

- TopoFisher main method, controlled GRF experiment, conclusions, and Fisher
  evaluation appendices: READ. It is a material neighbour and forces
  repositioning; see `overlap_2605.07720.md`.
- arXiv 2605.08541 main text: READ. The ID is correct and the mandatory debt is
  discharged; see `overlap_2605.08541.md`.
- arXiv 2310.20657 abstract: VERIFIED. "Structured ambiguity sets" is occupied
  terminology; no claim should rest on that phrase alone.
- Nuisance-hardened compression (1903.01473) abstract reverified: it derives
  asymptotically Fisher-preserving, nuisance-insensitive compression for
  marginal likelihood-free inference. It remains a close methodological
  predecessor to the efficient-score construction.

Repositioning outcome:

- **RETIRED:** any broad claim to the first learned-representation or learned-
  summary benchmark with an exact/known Fisher ceiling on Gaussian fields.
- **LIVE BUT UNCLAIMED AS FIRST:** declared physics-derived shift, exact
  nuisance-adjusted conditional-score certification of frozen features,
  strict invalidity gates, and pairing with nonlocal KL/Le Cam floors.
- **NOT-FOUND statement:** the exact full combination above was not found in
  this targeted pass. This is insufficient for priority language because the
  pass is not a systematic citation-graph or multidisciplinary database review.

Limitations: arXiv/web coverage, English queries, targeted rather than
systematic review. No novelty/priority claim is authorized by this pass.

## Pass 3 — 2026-08-28 (workshop / short methods note)

Targeted read of four assigned neighbours for the methods-note
related-work opening. Queries + retrieval attempts (2026-08-28):

1. exact arXiv lookup `1802.03537` (IMNN) — PDF retrieved
2. exact arXiv lookup `1903.01473` (Alsing–Wandelt) — PDF retrieved, **full text**
3. `Robinson 1995 Gaussian semiparametric estimation long range dependence local Whittle PDF`
4. Project Euclid `10.1214/aos/1176324317` — Open Access; curl blocked by Incapsula WAF, browser PDF download succeeded
5. LSE eprints `https://researchonline.lse.ac.uk/id/eprint/1120/` (`full_text_status: none`)
6. `Donoho Liu 1991 Geometrizing rates of convergence II` — author reprint retrieved
   from `https://web.stanford.edu/dept/statistics/cgi-bin/donoho/wp-content/uploads/2018/08/GeoII.pdf`

Read/verification actions:

- IMNN (1802.03537) full text: READ. Occupies average-case Fisher
  maximisation of learned summaries. See `overlap_1802.03537.md`.
- Alsing & Wandelt (1903.01473) **full text**: READ. Eq. (11) is the
  efficient-score / Schur projection used as LFI compression under a
  sampled prior. Closest score-geometry predecessor. See
  `overlap_1903.01473.md`.
- Donoho & Liu (1991) Geometrizing rates II: READ (method + main
  theorems; OCR of scanned author reprint pp. 633–638). Hellinger
  modulus and hardest two-point subproblem. See
  `overlap_donoho_liu_1991.md`.
- Robinson (1995) local Whittle, *Ann. Statist.* 23(5) 1630–1661:
  **READ** (full 32-page IMS scan). Theorems 1–2: consistency without
  Gaussianity; \(\sqrt{m}(\hat H-H_0)\to N(0,1/4)\). See
  `overlap_robinson_1995.md`. Project Euclid is Open Access (no login);
  curl was WAF-blocked, browser downloaded the same 32-page IMS scan.

Repositioning outcome (workshop note):

- **UNCHANGED:** broad exact-ceiling GRF/learned-summary priority stays
  retired (TopoFisher). Related-work paragraph 1 is TopoFisher.
- **SHARPENED, STILL UNCLAIMED AS FIRST:** Alsing–Wandelt Eq. (11) is
  the occupied efficient-score projection. CI uses a related object as
  a frozen-representation certificate against exact \(I_{\mathrm{eff},X}\),
  under a declared physics-derived shift, with separate local / Bayes /
  Le Cam ledgers and strict failure gates. That combination was not
  found in this targeted pass either.
- **IMPORTED, NOT CLAIMED:** Robinson local Whittle (baseline; now READ)
  and Donoho–Liu modulus (geometry of the minimax ledger).

NOT-FOUND statement: the combination in the live contribution map was
not found among these four reads. This pass is still targeted, not a
systematic citation-graph review. **No priority language is authorized.**

Limitations: four assigned papers only; English; no Semantic Scholar
graph walk. Assigned Pass 3 reads are complete. CoS owns
`external_publication_ready`; this pass still does not authorize
priority language.
