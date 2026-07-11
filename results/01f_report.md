# Experiment 01f — simulation validation of summary pairs

Overall: **FAIL**

| cell | surrogate joint KL | kNN joint KL ± SEM | exact raw joint KL | agreement |
|---|---:|---:|---:|---|
| B=0.0,m=1 | 0.500 | 0.615 ± 0.008 | 200.573 | PASS |
| B=0.0,m=6 | 0.500 | 0.826 ± 0.013 | 172.235 | FAIL |
| B=0.0,m=24 | 0.499 | 1.176 ± 0.087 | 163.415 | FAIL |
| B=0.1,m=1 | 0.500 | 0.622 ± 0.005 | 181.320 | PASS |
| B=0.1,m=6 | 0.499 | 0.830 ± 0.015 | 140.462 | FAIL |
| B=0.1,m=24 | 0.501 | 1.203 ± 0.090 | 110.888 | FAIL |
| B=0.25,m=1 | 0.500 | 0.607 ± 0.005 | 155.362 | PASS |
| B=0.25,m=6 | 0.500 | 0.809 ± 0.027 | 100.637 | FAIL |
| B=0.25,m=24 | 0.501 | 1.083 ± 0.043 | 53.682 | FAIL |
| B=0.5,m=1 | 0.500 | 0.610 ± 0.002 | 117.900 | PASS |
| B=0.5,m=6 | 0.500 | 0.800 ± 0.017 | 51.848 | FAIL |
| B=0.5,m=24 | 0.501 | 1.013 ± 0.065 | 11.692 | FAIL |
| B=1.0,m=1 | 0.500 | 0.600 ± 0.003 | 62.960 | PASS |
| B=1.0,m=6 | 0.500 | 0.760 ± 0.014 | 10.928 | FAIL |
| B=1.0,m=24 | 0.502 | 0.811 ± 0.098 | 106.947 | FAIL |

Passing cells have agreement between a moment surrogate and an independent simulation-based estimator. This supports a provisional map but is not an analytic summary certificate.
