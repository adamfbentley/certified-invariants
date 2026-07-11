# Experiment 01a — exact raw-field minimax geometry

Overall: **PASS**

| gate | criterion | outcome |
|---|---|---|
| G-01a-1 | separation nondecreasing in B | PASS |
| G-01a-2 | separation nonincreasing in m | PASS |
| G-01a-3 | nonsaturated |joint KL - 0.5| < 0.02 | PASS |
| G-01a-4 | least-favourable pairs remain in declared bounds | PASS |

| B | m | indistinguishable separation | RMSE lower bound | joint KL |
|---:|---:|---:|---:|---:|
| 0 | 1 | 0.028198 | 0.007050 | 0.502159 |
| 0 | 6 | 0.011353 | 0.002838 | 0.495629 |
| 0 | 24 | 0.005640 | 0.001410 | 0.491727 |
| 0.1 | 1 | 0.054272 | 0.013568 | 0.501514 |
| 0.1 | 6 | 0.034204 | 0.008551 | 0.499921 |
| 0.1 | 24 | 0.025122 | 0.006281 | 0.501416 |
| 0.25 | 1 | 0.085474 | 0.021368 | 0.500719 |
| 0.25 | 6 | 0.057202 | 0.014301 | 0.502831 |
| 0.25 | 24 | 0.033325 | 0.008331 | 0.500782 |
| 0.5 | 1 | 0.125757 | 0.031439 | 0.499182 |
| 0.5 | 6 | 0.066870 | 0.016718 | 0.499502 |
| 0.5 | 24 | 0.046216 | 0.011554 | 0.499796 |
| 1 | 1 | 0.166040 | 0.041510 | 0.499704 |
| 1 | 6 | 0.092651 | 0.023163 | 0.498346 |
| 1 | 24 | 0.073901 | 0.018475 | 0.499509 |

`B` is the maximum absolute log-spectral correction on the observed band. The table is an exact full-field result for the declared Gaussian experiment. It is not yet the raw-vs-summary headroom result; that requires projection through the summary distribution or conditional-score estimation.
