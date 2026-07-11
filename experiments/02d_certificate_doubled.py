"""Experiment 02d — doubled certificate replication after 02c marginal fail.

Immutable criterion: with 16 independent 30k-sample certificate datasets,
>=90% of 10,000 bootstrap replicate means must have a valid nonnegative Schur
complement. Failure retires this model's induced-information claim.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from certinv.benchmark import BenchmarkTask, ParameterPoint  # noqa: E402
from certinv.certification import certify_summary_representation  # noqa: E402
from certinv.information import effective_information  # noqa: E402
from certinv.training import train_summary_bayes  # noqa: E402


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
POINT = ParameterPoint(0.5, 0.0, 0.1)
RESULTS = ROOT / "results"


def main():
    import torch

    torch.set_num_threads(1)
    model, _ = train_summary_bayes(
        TASK, bottleneck_dim=3, n_steps=1_200, batch_size=256, seed=0
    )
    certs = [
        certify_summary_representation(
            model, TASK, POINT, n=30_000, seed=900_000 + replicate
        )
        for replicate in range(16)
    ]
    matrices = np.asarray([item.induced_cross_moment_fisher for item in certs])
    mean = matrices.mean(axis=0)
    full = certs[0].full_effective_information
    induced = effective_information(mean, target=0, nuisances=(1, 2))
    rng = np.random.default_rng(920_000)
    values = []
    invalid = 0
    for _ in range(10_000):
        matrix = matrices[rng.integers(0, 16, 16)].mean(axis=0)
        try:
            values.append(effective_information(matrix, target=0, nuisances=(1, 2)))
        except ValueError:
            invalid += 1
    values = np.asarray(values)
    valid_fraction = len(values) / 10_000
    passed = valid_fraction >= 0.90
    report = {
        "experiment": "02d_certificate_doubled",
        "trigger": "02c bootstrap valid fraction 0.8807",
        "replicates": 16,
        "samples_per_replicate": 30_000,
        "valid_fraction": valid_fraction,
        "invalid_count": invalid,
        "induced_effective_information": induced,
        "full_effective_information": full,
        "information_fraction": induced / full,
        "bootstrap_median": float(np.median(values)),
        "bootstrap_lower_95": float(np.quantile(values, 0.025)),
        "bootstrap_upper_95": float(np.quantile(values, 0.975)),
        "gate": {
            "name": "G-02d-1",
            "criterion": ">=90% valid bootstrap Schur complements with 16 replicates",
            "pass": bool(passed),
        },
        "pass": bool(passed),
        "disposition": "CERTIFICATE_RETAINED" if passed else "CERTIFICATE_RETIRED",
    }
    (RESULTS / "02d_certificate_doubled.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (RESULTS / "02d_report.md").write_text(
        "\n".join(
            [
                "# Experiment 02d — doubled certificate replication",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                f"Valid bootstrap fraction: `{valid_fraction:.4f}`.",
                f"Information fraction: `{induced/full:.4f}`.",
                f"95% induced-information interval: "
                f"`[{report['bootstrap_lower_95']:.6f}, {report['bootstrap_upper_95']:.6f}]`.",
                "",
                f"Disposition: **{report['disposition']}**.",
                "",
            ]
        )
    )
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
