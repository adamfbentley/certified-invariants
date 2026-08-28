# Literature — annotated link index

Compiled 2026-07-08 (web pass; queries and dates logged in LOG.md). Status
tags: READ / SKIMMED / UNREAD. Per methodology rule 7, nothing here counts
as a "logged literature pass" for priority language until the relevant
papers are actually read and a not-found statement is written against
specific queries — this index is the map, not the pass.

## 1. Mandatory near-neighbour reads (Stage 0.4, blocking)

- [Discovering Scaling Exponents with Physics-Informed Müntz–Szász Networks](https://arxiv.org/abs/2601.22751) —
  arXiv 2601.22751 (2026-01-30). READ 2026-07-08 — see
  [overlap_2601.22751.md](overlap_2601.22751.md). Verdict: no contact with
  this project's claims (RQ1–3) — no encoder, no nuisance class, no
  ceilings, no rediscovery/distillation question; the exponent-recovery
  contact point belongs to the parent project's ledger. Their I.7
  log-correction failure is *motivating* evidence for the structured-
  nuisance objective. No repositioning required; add an MSN summary-head
  baseline to the Stage-1.2 candidate list. Companion architecture paper:
  [Müntz–Szász Networks: Neural Architectures with Learnable Power-Law Bases](https://arxiv.org/abs/2512.22222) (arXiv 2512.22222).
- [Tokens-per-Parameter Coverage Is Critical for Robust LLM Scaling Law
  Extrapolation](https://arxiv.org/abs/2605.08541) — READ 2026-07-11; see
  [overlap memo](overlap_2605.08541.md). The ID was correct: its relevance is
  Jacobian-geometry identifiability of fitted scaling exponents, not a shared
  application. Reading debt discharged; no claim collision.

## 2. Learned summary statistics / SBI (the occupied neighbours)

- [Automatic physical inference with information maximising neural networks](https://arxiv.org/abs/1802.03537) —
  Charnock, Lavaux & Wandelt, arXiv 1802.03537. READ 2026-08-28 — see
  [overlap_1802.03537.md](overlap_1802.03537.md). Canonical IMNN:
  maximise Fisher information of learned summaries. Average-case, no
  declared nuisance class. Occupied method line; not a claim collision
  on the live nuisance-adjusted certificate.
- [Nuisance hardened data compression for fast likelihood-free inference](https://arxiv.org/abs/1903.01473) —
  Alsing & Wandelt, arXiv 1903.01473. READ 2026-08-28 (full text) — see
  [overlap_1903.01473.md](overlap_1903.01473.md). Eq. (11) is the
  efficient-score / Schur projection used as LFI compression under a
  sampled prior. Closest score-geometry predecessor; still
  marginalisation, not minimax. Must cite; do not claim the projection.
- [INFERNO: Inference-Aware Neural Optimisation](https://arxiv.org/abs/1806.04743) —
  de Castro & Dorigo, arXiv 1806.04743. UNREAD. Summaries minimising
  expected posterior uncertainty accounting for nuisances (HEP line).
- [Dealing with Nuisance Parameters using ML in HEP: a Review](https://arxiv.org/abs/2007.09121) —
  arXiv 2007.09121. UNREAD. Survey of the nuisance-aware HEP toolbox;
  useful to prove the "no strict minimax" claim across a whole field.
- [OASIS: Observation-Aware Simulation-Based Inference via Distributional Matching](https://arxiv.org/abs/2606.22572) —
  arXiv 2606.22572 (2026). UNREAD. Embeds the observation model in the
  simulator; MMD reweighting; avoids handcrafted summaries. Robustness to
  observational pipeline, not worst-case over a structured class.
- [TopoFisher: Learning Topological Summary Statistics by Maximizing Fisher Information](https://arxiv.org/abs/2605.07720) —
  arXiv 2605.07720 (2026). READ 2026-07-11; see
  [overlap memo](overlap_2605.07720.md). Direct material neighbour: learned
  summaries on controlled Gaussian random fields are graded against known
  total Fisher information. Broad exact-ceiling priority language is retired.

## 3. Misspecification-robust SBI (adjacent robustness line)

- [Misspecification-robust Sequential Neural Likelihood for SBI](https://arxiv.org/abs/2301.13368) — arXiv 2301.13368. UNREAD.
- [Simulation-based Bayesian inference under model misspecification](https://arxiv.org/abs/2503.12315) — arXiv 2503.12315. UNREAD. Survey of the three current strategies (robust summaries, generalised Bayes, error modelling).
- [Misspecification-robust amortised SBI using variational methods](https://arxiv.org/abs/2509.05724) — arXiv 2509.05724. UNREAD.

Positioning note: this line hardens inference against *unmodelled*
misspecification; ours declares a *parametric, physically structured*
class and trains worst-case against it. Different objects — say so
explicitly in any write-up.

## 4. DRO / adversarial min-max (the method line)

- [Certifying Some Distributional Robustness with Principled Adversarial Training](https://arxiv.org/abs/1710.10571) —
  Sinha, Namkoong & Duchi, arXiv 1710.10571. UNREAD. Wasserstein-ball
  DRO with certificates; the "generic balls" contrast case.
- [Learning Models with Uniform Performance via Distributionally Robust Optimization](https://arxiv.org/abs/1810.08750) —
  Duchi & Namkoong, arXiv 1810.08750. UNREAD. f-divergence-ball line.
- [Invariant Risk Minimization](https://arxiv.org/abs/1907.02893) —
  Arjovsky et al., arXiv 1907.02893. UNREAD. Positioning only (the
  spurious-features export market; out of scope empirically).
- Structured-ambiguity DRO is active in 2025–26 — generic/statistical
  structure, not physically derived classes, but check before claiming:
  [DR set representation learning under element corruption](https://arxiv.org/abs/2605.30089) (2605.30089),
  [DR classification for multi-source with hierarchical ambiguity sets](https://arxiv.org/abs/2601.21315) (2601.21315),
  [Designing ambiguity sets for DRO](https://arxiv.org/abs/2510.00599) (2510.00599),
  [Structured credal learning](https://arxiv.org/abs/2603.14070) (2603.14070).
- [Structured ambiguity sets for distributionally robust optimization](https://arxiv.org/abs/2310.20657) —
  Chaouach, Oomen & Boskos. ABSTRACT VERIFIED 2026-07-11. Exploits component
  independence to construct lower-dimensional optimal-transport ambiguity
  sets with faster statistical shrinkage. It owns the general terminology;
  this project's distinction must be the physics-derived parametric class.

## 5. Rediscovery + symbolic distillation (the legibility line)

- [Discovering Symbolic Models from Deep Learning with Inductive Biases](https://arxiv.org/abs/2006.11287) —
  Cranmer et al., arXiv 2006.11287. UNREAD. The distillation template:
  sparse latents → symbolic regression → closed forms that generalise OOD
  better than the network. Stage 1.3's methodological anchor.
- [Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl](https://arxiv.org/abs/2305.01582) —
  Cranmer, arXiv 2305.01582. UNREAD. The tool (requirements.txt: pysr).
- [AI Feynman: a physics-inspired method for symbolic regression](https://arxiv.org/abs/1905.11481) —
  Udrescu & Tegmark, arXiv 1905.11481. UNREAD. Alternative pipeline.
- [Machine learning phases of matter](https://arxiv.org/abs/1605.01735) —
  Carrasquilla & Melko, arXiv 1605.01735. UNREAD. The origin of the
  NN-finds-order-parameters line; intro-chapter citation.
- [Discovering physical concepts with neural networks (SciNet)](https://arxiv.org/abs/1807.10300) —
  Iten et al., arXiv 1807.10300. UNREAD. Rediscovery framing precedent.
- [Interpretable Machine Learning in Physics: A Review](https://arxiv.org/abs/2503.23616) —
  arXiv 2503.23616 (2025). UNREAD. Recent survey — mine its bibliography
  for Binder-cumulant/observable-rediscovery precedents before claiming
  the rediscovery experiment is novel.

## 6. Convergence / Platonic Representation Hypothesis (Stage 2)

- [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) —
  Huh et al., arXiv 2405.07987. UNREAD. The framing paper.
- [Revisiting the Platonic Representation Hypothesis: An Aristotelian View](https://arxiv.org/abs/2602.14486) — arXiv 2602.14486 (2026). UNREAD.
- [Back into Plato's Cave: Examining Cross-modal Representational Convergence at Scale](https://arxiv.org/abs/2604.18572) —
  arXiv 2604.18572 (2026). UNREAD. Reports the observational evidence is
  fragile / evaluation-regime-dependent at scale.
- [Convergence Without Understanding](https://arxiv.org/abs/2605.23315) — arXiv 2605.23315 (2026). UNREAD.

Positioning note: the 2026 critical literature *strengthens* Stage 2's
value — the empirical evidence is contested, so a setting where
convergence is provable or precisely falsifiable is timely.

## 7. Semiparametric efficiency (the exact adversarial answer key)

Added 2026-07-08. The local worst-case-over-nuisance object is classical:
the partial/effective Fisher information I_eff = I_αα − I_αν I_νν⁻¹ I_να
and the efficient (Neyman-orthogonalized) score. In the Gaussian testbed
both are closed-form — see ROADMAP Stage 0.5. This is a *tool* import, not
a competitor: no one in this line trains encoders.

- Bickel, Klaassen, Ritov & Wellner, *Efficient and Adaptive Estimation
  for Semiparametric Models* (book; the standard reference). UNREAD
  (targeted chapters: tangent spaces, efficient influence functions).
- [Double/Debiased Machine Learning for Treatment and Structural Parameters](https://arxiv.org/abs/1608.00060) —
  Chernozhukov et al., arXiv 1608.00060. UNREAD. Neyman orthogonality as
  used in modern ML; the vocabulary bridge for ML readers.
- Caution (parent lesson, PROPOSAL_v1 priority-language note): the parent
  already retired a "first minimax bound" claim once its floor mapped onto
  Donoho/Armstrong–Kolesár machinery. Same discipline here: I_eff is
  imported, cited machinery — the contribution is its use as a training
  target/certificate for encoders, never the bound itself.

## 7b. Gaussian sequence models / long-memory estimation (the testbed's classical identity)

Added 2026-07-08 from the structural reasoning note (docs/SCORE_GEOMETRY.md
§3); references from model knowledge, VERIFY on read. The testbed is a
Gaussian sequence model with RG-structured variance profile; α-estimation
is memory-parameter estimation. A semiparametric statistician will
recognize it on sight — cite first, and use the classical estimator as a
baseline.

- Robinson (1995), *Gaussian semiparametric estimation of long range
  dependence*, Ann. Statist. — the local Whittle estimator; the classical
  optimal summary for this problem and the mandatory Stage-1.2 baseline.
  READ 2026-08-28 — see [overlap_robinson_1995.md](overlap_robinson_1995.md).
  Cite as the named Stage-1.2 baseline; do not claim the estimator. Follow the citation trail for corrections-to-scaling robustness
  work in the long-memory literature.
- Pinsker's theorem / Efromovich–Pinsker adaptation / Lepski's method —
  sharp-constant minimax and adaptation theory for Gaussian sequence
  models (textbook: Tsybakov, *Introduction to Nonparametric Estimation*;
  Johnstone, *Gaussian Estimation* draft). UNREAD (targeted chapters).
  Relevance: the one setting where classical minimax answers are sharp
  including constants — learned robustness can be compared to them, not
  just bounded.
- Hunt–Stein theorem / invariance and minimaxity (textbook treatment:
  Lehmann & Casella, *Theory of Point Estimation*; Lehmann & Romano,
  *Testing Statistical Hypotheses*). UNREAD (targeted chapters).
  STATUS REVISED (SCORE_GEOMETRY_II §2.1): the correction family is not
  a group action, so the theorem does not apply to it; relevance
  narrowed to the amplitude reduction and the reparameterized
  fixed-ω̃ exponential-correction family (unbounded class only).
- Functional-minimax canon (replaces the Pinsker framing per
  SCORE_GEOMETRY_II §2.2 — all UNREAD, model-knowledge-grade):
  Koshevnik–Levit; Ibragimov–Khasminskii; Donoho–Liu ("Geometrizing
  rates of convergence") READ 2026-08-28 (II, method/theorems; see
  [overlap_donoho_liu_1991.md](overlap_donoho_liu_1991.md)) and Donoho (1994, hardest 1-d subproblem);
  Cai–Low (functionals); Golubev–Nussbaum–Zhou (2010, asymptotic
  equivalence of spectral density estimation to white noise on the
  log-spectrum — the license for the sequence-model identity).
- Local Whittle robustness line (extends the Robinson entry):
  Andrews–Guggenberger (local polynomial Whittle, bias under
  corrections to scaling); Andrews–Sun. UNREAD. These are the classical
  answers to exactly our ν₂k^(−ω̃) contamination — mandatory before
  claiming the minimax-training gap.
- Wavelet estimation of scaling exponents: Abry–Veitch (1998);
  Moulines–Roueff–Taqqu (wavelet Whittle); Bruna–Mallat (scattering).
  UNREAD. Relevance: the classical multiresolution estimators for this
  exact problem; also grounds the falsifiable CNN-filter prediction
  (SCORE_GEOMETRY_II §II.5).
- Davies (1977, 1987), "Hypothesis testing when a nuisance parameter is
  present only under the alternative"; Andrews–Ploberger. UNREAD.
  Relevance: BLOCKING trap T1 — ω̃ unidentified at ν₂=0, FIM singular
  on the boundary; governs the conventions of every ceiling/floor
  computation (ROADMAP Stage 0.5 (iii)).

## 8. The exact-answer-key genre (must out-position, not just the SBI line)

Added 2026-07-08. "Benchmark with tractable ground truth" is an occupied
*genre* even though no one grades encoders against Fisher ceilings.
Reviewers will name these; the proposal should too.

- [Benchmarking Simulation-Based Inference](https://arxiv.org/abs/2101.04653) —
  Lueckmann et al., arXiv 2101.04653 (sbibm). UNREAD. Tasks with reference
  posteriors; grades *inference algorithms*, not representations, and has
  no information ceilings.
- [Beyond Normal: On the Evaluation of Mutual Information Estimators](https://arxiv.org/abs/2306.11078) —
  Czyż et al., arXiv 2306.11078. UNREAD. Tractable-ground-truth MI
  benchmark; grades *estimators of a functional*, not learned encoders.
- [Variational Autoencoders and Nonlinear ICA: A Unifying Framework (iVAE)](https://arxiv.org/abs/1907.04809) —
  Khemakhem et al., arXiv 1907.04809. UNREAD. The identifiable-
  representation-learning line (with the nonlinear-ICA results of
  Hyvärinen et al.): "identifiability" there means recoverability of
  latents up to equivalence, NOT information certificates — but the line
  owns the word; disambiguate explicitly in any write-up.

## Gap status after the 2026-08-28 Pass 3 (workshop reads)

IMNN and Alsing–Wandelt are now READ in full. Alsing–Wandelt Eq. (11)
occupies the efficient-score projection as LFI compression under a
sampled prior. Donoho–Liu (1991) II is READ for the modulus / hardest
two-point geometry of the minimax ledger. Robinson (1995) is now READ. The live combination (declared physics-derived shift,
nuisance-adjusted conditional-score certificates, unmerged local/Bayes/
minimax ledgers, exact KL/Le Cam floors, strict failure gates) was not
found. No priority claim is authorized.

## Gap status after the 2026-07-11 targeted pass

Strict minimax training of representation encoders against a *declared,
parametric, physically structured* nuisance class, graded with nuisance-
adjusted conditional scores and paired nonlocal floors: **not found in the
targeted pass, but no priority claim is authorized**. Nearest occupied lines
remain nuisance-hardened compression, misspecification-robust SBI, and DRO.
TopoFisher is now recognized as a direct exact-ceiling learned-summary/GRF
predecessor, so the tractable-ground-truth genre overlaps the original
benchmark premise rather than merely adjoining it. The remaining contribution
must be stated narrowly, and the semiparametric machinery is imported rather
than claimed.
