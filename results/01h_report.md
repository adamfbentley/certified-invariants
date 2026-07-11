# Experiment 01h — high-sample pivot audit

Overall: **PASS**

Disposition: **PIVOT_TO_CERTIFIED_BENCHMARK_TRACK**

| cell | surrogate headroom | k20 joint KL ± SEM | lower 3 SEM | gates |
|---|---:|---:|---:|---|
| B=0.1,m=24 | 1.834 | 1.104 ± 0.042 | 0.980 | PASS |
| B=0.25,m=6 | 1.704 | 0.823 ± 0.003 | 0.814 | PASS |
| B=0.25,m=24 | 1.888 | 1.097 ± 0.054 | 0.934 | PASS |
| B=0.5,m=1 | 1.790 | 0.606 ± 0.002 | 0.599 | PASS |
| B=0.5,m=6 | 1.878 | 0.782 ± 0.008 | 0.757 | PASS |
| B=0.5,m=24 | 1.967 | 1.041 ± 0.042 | 0.915 | PASS |
| B=1.0,m=1 | 1.694 | 0.591 ± 0.003 | 0.581 | PASS |
| B=1.0,m=6 | 1.964 | 0.701 ± 0.007 | 0.681 | PASS |

The pivot is supported by high-sample simulation evidence, not an analytic formula for the log-width likelihood. The certified benchmark track keeps exact full-data ceilings/floors and treats summary global KL as an estimator with uncertainty.
