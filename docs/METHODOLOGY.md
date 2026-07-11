# Methodology — process rules (inherited, binding)

Learned in the parent project, where each rule exists because its absence
caused a documented failure. The failure references are parent-repo reports.

1. **Preregistered, immutable gates.** Every experiment declares its
   acceptance criteria in the experiment file BEFORE running. A failed gate
   stands in the ledger; post-hoc analysis goes in a separated "Post-hoc
   notes" section; corrected criteria are preregistered into the NEXT run.
   (Failure that taught this: two calibration gates relabeled after the
   fact before exp85c did it properly with an analytic prediction.)

2. **Blinding with commit hashes.** For any prediction-vs-truth test:
   predictions written + SHA256 + committed before truth is computed or
   loaded; both hashes in the report. State in every report that
   single-agent blinding is a discipline device, not information isolation.

3. **Ceilings as leakage detectors.** Any estimator/encoder apparently
   beating an exact information ceiling is a bug, full stop. Hunt it.
   (This caught a KDE self-inclusion bias and a leaked-label bug in the
   parent project.)

   A finite-sample point estimate above a ceiling therefore triggers an audit;
   it is never clipped. Near q=1, adjudication follows the replicated protocol
   in `CERTIFICATE_TIERS.md`: a bootstrap lower 95% endpoint above the exact
   ceiling fails. This rule was frozen only after the exact-score positive
   control demonstrated nominal point overshoot with correct interval coverage.

4. **Invariant-based optimizer checks.** Adversarial/min-max optimizations
   must satisfy nesting and monotonicity invariants (larger class ⇒ larger
   confusion; more atoms ⇒ no worse). Violations = under-convergence: fix
   by exact warm-starting from the nested solution, never by rerunning
   until it passes. (Caught twice in the parent: exp81 private/shared,
   exp83 hull atoms.)

5. **Executor/reviewer separation.** Whoever (human or model) runs an
   experiment reports findings only — no verdicts, no claims language, no
   relabeling. Review happens in a separate session/document.

6. **Compare each model to ITS OWN appropriate ceiling.** A summary-level
   encoder is graded against the summary-level ceiling, a raw-field encoder
   against the raw-field ceiling. (Parent exp81 anomaly 8: using the wrong
   ceiling produced a false gate failure.)

7. **No priority/novelty language without a logged literature pass**
   (queries + dates + not-found statements). The parent retired its own
   "first minimax bound" claim. TopoFisher also precludes broad priority on an
   exact-ceiling GRF benchmark. This project evaluates the narrower combination
   of structured physical shift, nuisance-adjusted conditional-score
   certification, and paired nonlocal floors; it does not claim new statistics.

8. **Every claim is a fraction of a computed ceiling** (or a floor-relative
   statement). If a result can't be stated that way, it isn't ready.

9. **Amplitude/normalization invariance checks on any hand-built linear
   estimator** (weights annihilate constants; unit or documented response
   to the target direction). (Parent exp85b: a non-invariant affine center
   produced a spectacular silent failure on a short design.)

10. **Scope freeze.** New framings, however beautiful, enter through the
    roadmap's gates or wait. The parent project's most expensive habit was
    reframing instead of finishing.
