# Experiment 11 — tiered cross-omega scorecard

Overall tiered gate: **PASS**

The uniform Tier-1 protocol remains an Experiment-08 failure. Tier 2 adds certificate samples only; no model is retrained or replaced in the scientific estimand (deterministic training is replayed to recover the frozen representation).

| omega | T1/T2 | mean q ± SEM | mean induced Ieff | angle |
|---:|---:|---:|---:|---:|
| 0.3 | 4/1 | 0.03232 ± 0.00503 | 1.2256 | 9.666° |
| 0.5 | 5/0 | 0.04118 ± 0.00689 | 3.7027 | 14.984° |
| 1 | 5/0 | 0.05005 ± 0.01469 | 12.1314 | 25.119° |
| 1.5 | 4/1 | 0.02043 ± 0.00721 | 7.7818 | 32.150° |
| 2.5 | 4/1 | 0.06525 ± 0.01325 | 38.1165 | 41.228° |

All 25 model/seed cells are certified under the tiered protocol. This does not imply uniform Tier-1 reliability.

Angle vs mean q: Spearman rho=0.400, p=0.505. Angle vs mean absolute induced information: rho=0.900, p=0.037. Both are descriptive five-cell audits.
