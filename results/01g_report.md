# Experiment 01g — bias-corrected pair validation

Overall: **FAIL**

| cell | surrogate joint KL | corrected kNN joint KL ± SEM | agreement |
|---|---:|---:|---|
| B=0.0,m=1 | 0.500 | 0.609 ± 0.003 | PASS |
| B=0.0,m=6 | 0.500 | 0.886 ± 0.023 | FAIL |
| B=0.0,m=24 | 0.499 | 1.305 ± 0.079 | FAIL |
| B=0.1,m=1 | 0.500 | 0.615 ± 0.007 | PASS |
| B=0.1,m=6 | 0.499 | 0.857 ± 0.022 | FAIL |
| B=0.1,m=24 | 0.501 | 1.193 ± 0.038 | FAIL |
| B=0.25,m=1 | 0.500 | 0.606 ± 0.004 | PASS |
| B=0.25,m=6 | 0.500 | 0.818 ± 0.016 | FAIL |
| B=0.25,m=24 | 0.501 | 1.136 ± 0.088 | FAIL |
| B=0.5,m=1 | 0.500 | 0.601 ± 0.003 | PASS |
| B=0.5,m=6 | 0.500 | 0.820 ± 0.015 | FAIL |
| B=0.5,m=24 | 0.501 | 1.028 ± 0.037 | FAIL |
| B=1.0,m=1 | 0.500 | 0.597 ± 0.010 | PASS |
| B=1.0,m=6 | 0.500 | 0.694 ± 0.010 | FAIL |
| B=1.0,m=24 | 0.502 | 0.726 ± 0.055 | FAIL |

No corrected estimate was clipped at zero.
