"""Experiment 02c — replicated certificate after G-02-3 failure.

Retrain the predeclared Bayes seed 0 model, then average eight independent
cross-fitted induced-Fisher matrices before taking the nuisance Schur
complement. This changes estimator replication, not the trained objective.

G-02c-1 mean PSD; G-02c-2 >=90% valid 10,000 bootstrap Schur complements;
G-02c-3 no data-processing violation; G-02c-4 mean cross/prediction matrix
difference <10%.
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
    certificates = [
        certify_summary_representation(
            model, TASK, POINT, n=30_000, seed=900_000 + replicate
        )
        for replicate in range(8)
    ]
    cross = np.asarray([item.induced_cross_moment_fisher for item in certificates])
    prediction = np.asarray([item.induced_prediction_fisher for item in certificates])
    cross_mean = cross.mean(axis=0)
    prediction_mean = prediction.mean(axis=0)
    full_effective = certificates[0].full_effective_information
    induced = effective_information(cross_mean, target=0, nuisances=(1, 2))
    rng = np.random.default_rng(910_000)
    bootstrap = []
    invalid = 0
    for _ in range(10_000):
        matrix = cross[rng.integers(0, 8, 8)].mean(axis=0)
        try:
            bootstrap.append(effective_information(matrix, target=0, nuisances=(1, 2)))
        except ValueError:
            invalid += 1
    values = np.asarray(bootstrap)
    valid_fraction = len(values) / 10_000
    difference = float(
        np.linalg.norm(cross_mean - prediction_mean) / np.linalg.norm(cross_mean)
    )
    gates = {
        "G-02c-1": {"pass": bool(np.min(np.linalg.eigvalsh(cross_mean)) > 0), "criterion": "replicate-mean matrix positive definite"},
        "G-02c-2": {"pass": bool(valid_fraction >= 0.90), "criterion": ">=90% valid bootstrap Schur complements"},
        "G-02c-3": {"pass": bool(induced <= full_effective), "criterion": "induced effective information <= exact full"},
        "G-02c-4": {"pass": bool(difference < 0.10), "criterion": "cross/prediction mean matrix difference <10%"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "02c_certificate_replication",
        "model": "Bayes summary bottleneck seed 0",
        "point": {"alpha": 0.5, "log_amplitude": 0.0, "correction": 0.1, "omega": 1.0},
        "independent_certificate_replicates": 8,
        "samples_per_replicate": 30_000,
        "full_effective_information": full_effective,
        "induced_effective_information": induced,
        "information_fraction": induced / full_effective,
        "bootstrap_valid_fraction": valid_fraction,
        "bootstrap_invalid": invalid,
        "bootstrap_median": float(np.median(values)),
        "bootstrap_lower_95": float(np.quantile(values, 0.025)),
        "bootstrap_upper_95": float(np.quantile(values, 0.975)),
        "relative_matrix_disagreement": difference,
        "mean_eigenvalues": np.linalg.eigvalsh(cross_mean).tolist(),
        "gates": gates,
        "pass": passed,
    }
    (RESULTS / "02c_certificate_replication.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (RESULTS / "02c_report.md").write_text(
        "\n".join(
            [
                "# Experiment 02c — replicated representation certificate",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                f"Induced/full effective information: `{induced:.6f}/{full_effective:.6f}` "
                f"= `{induced/full_effective:.4f}`.",
                f"Bootstrap 95% interval for induced information: "
                f"`[{report['bootstrap_lower_95']:.6f}, {report['bootstrap_upper_95']:.6f}]`.",
                f"Valid bootstrap fraction: `{valid_fraction:.4f}`.",
                "",
            ]
        )
    )
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
