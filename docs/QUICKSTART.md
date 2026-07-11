# Certified benchmark quickstart

Install the local package in editable mode:

```powershell
python -m pip install -e .
```

Create a frozen task and sample exact Fourier-mode observations:

```python
from certinv.benchmark import BenchmarkTask, ParameterPoint

task = BenchmarkTask(
    "fixed-omega-1-B-0.25",
    omega=1.0,
    correction_bound=0.25,
)
point = ParameterPoint(alpha=0.5, log_amplitude=0.0, correction=0.1)
batch = task.sample(point, n=1_000, seed=123)

log_widths = batch.log_widths()       # shape (1000, 7)
fields = batch.fields()               # keyed by lattice size
fisher = task.fisher(point)           # exact 3x3 full-data Fisher matrix
effective = task.effective_information(point)
```

Compute the exact raw-field Le Cam floor for the declared correction class:

```python
floor = task.raw_floor(sample_replicates=6)
print(floor.separation)       # indistinguishable alpha separation
print(floor.rmse_lower_bound) # separation/4 under the recorded KL criterion
```

Do not call `floor.separation` an RMSE. The conversion and constants are
separate fields by design.

The frozen first-release grid is available through:

```python
from certinv.benchmark import standard_tasks

tasks = standard_tasks()  # 25 fixed-omega x correction-bound tasks
```

## Metric ledgers

Every result belongs to exactly one primary ledger:

- `local_information`: induced effective Fisher divided by exact full
  effective Fisher at a declared regular parameter point.
- `bayes_risk`: prior-integrated loss under a declared prior.
- `minimax_risk`: independently evaluated worst-case loss over a declared
  parameter class.

Use `MetricRecord` to keep the ledger, seed set, uncertainty, and certificate
status attached to a result. Prior-averaged RMSE divided by local
`1/sqrt(I)` is deliberately not a supported information metric.

## Current evidence boundary

- Full-field likelihood, KL, scores, Fisher matrices, and raw Le Cam floors
  are analytic for the declared Gaussian experiment.
- Frozen-representation information is estimated by cross-fitted conditional
  scores and must pass PSD, data-processing, and uncertainty gates.
- The global seven-width likelihood is simulation-estimated; it is not
  advertised as analytic.
- `omega` is fixed per task. At zero correction it is unidentified and cannot
  be inserted into a regular Fisher nuisance block.
