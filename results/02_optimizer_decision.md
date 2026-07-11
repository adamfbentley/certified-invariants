# Experiment 02 — optimizer disposition

Decision: **BAYES TRAINING + INDEPENDENT WORST-CASE EVALUATION**

| method | worst MSE | seed CV | gate |
|---|---:|---:|---|
| hard max | 0.037980 | 0.371 | FAIL |
| group DRO | 0.060859 | 0.382 | FAIL |
| smooth max | 0.059535 | 0.077 | FAIL |
| Bayes training | 0.021885 | 0.079 | retained |
| constant alpha=.5 | 0.022500 | 0 | reference |

No further hyperparameter-only minimax reruns are authorized in this series.
