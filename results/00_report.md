# Experiment 00 — gate ledger (findings only)

Run: 2026-07-08, clean-repo port, sandbox Linux, numpy 2.4.2. Same RNG seeds/loop order as parent gates.

| gate | criterion | outcome |
|---|---|---|
| G-00-1 | per-band \|rel_err\| < 3*SEM | PASS (worst err/SEM = 2.78; max rel err = 0.0439) |
| G-00-2 | \|alpha_asym - target\| < 1e-3, all z | PASS |
| G-00-3 | KL within 3 SEM; FIM FD < 1e-6 | PASS (KL rel err = 0.0031; FIM FD = 1.71e-10) |
| G-00-4 | historical ratios within 10% of inherited | PASS (five seeds; diagnostic, not information fraction) |

## Reproduction deltas vs parent reference (legacy/testbed_gates_exp81.json)

- G1 max_rel_err delta: 0.000e+00
- G2 alpha_mc_logmean deltas: z=1.7: 0.000e+00, z=2.0: 0.000e+00, z=2.3: 0.000e+00
- G3 KL analytic delta: 0.000e+00; KL empirical delta: 0.000e+00

Deviations from parent gate outputs: matplotlib overlay figure omitted (headless port); all quantitative fields retained.

## Post-hoc notes

(none)