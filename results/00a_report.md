# Experiment 00a — conditional-score estimator gate

Overall: **PASS**

| gate | criterion | outcome |
|---|---|---|
| G-00a-1 | linear and quadratic relative error < 5% | PASS |
| G-00a-2 | absolute phase-null mean < 3 SEM | PASS |
| G-00a-3 | coarse information <= fine information + 3 combined SEM | PASS |

| representation | analytic information | estimate (mean ± SEM) |
|---|---:|---:|
| linear | 5.299849 | 5.311575 ± 0.129164 |
| quadratic | 10.599698 | 10.550863 ± 0.167500 |
| phase_null | 0.000000 | -0.003254 ± 0.003303 |
| coarse_binary | 5.092657 | 5.191403 ± 0.048831 |

The estimates use independent data replicates and held-out cross-moment conditional-score evaluation. The phase statistic is the no-leakage control; the binary statistic is a deterministic coarsening of mode power.

## Post-hoc notes

None.
