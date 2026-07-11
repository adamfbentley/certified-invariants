"""Experiment 16 — analytic cross-omega spectral-encoder certification.

For each fixed omega and five seeds, train the unchanged 600-step rank-three
spectral-power system. Because centered mode powers have identity covariance,
the frozen encoder subspace admits the population lower-bound Fisher matrix
``G.T P_A G`` with no Monte Carlo certificate noise.

Gates across all 25 runs: analytic q lower bound >=0.80; residual full-minus-
lower-bound Fisher is PSD; composite whitened-score error <5%; sufficient-
subspace maximum principal angle <5 degrees.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
from scipy.linalg import subspace_angles


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from certinv.benchmark import BenchmarkTask, ParameterPoint  # noqa: E402
from certinv.certification import analytic_linear_score_certificate  # noqa: E402
from certinv.learning import spectral_score_weight_matrix  # noqa: E402
from certinv.training import train_spectral_power_score  # noqa: E402


OMEGAS = (0.3, 0.5, 1.0, 1.5, 2.5)
SEEDS = tuple(range(5))
POINT = ParameterPoint(0.5, 0.0, 0.1)
RESULTS = ROOT / "results"


def tag(omega: float) -> str:
    return f"{omega:g}".replace(".", "p")


def path(omega: float) -> pathlib.Path:
    return RESULTS / f"16_spectral_omega{tag(omega)}.json"


def run_omega(omega: float, force: bool = False) -> dict:
    if omega not in OMEGAS:
        raise ValueError(f"omega must be one of {OMEGAS}")
    if path(omega).exists() and not force:
        return json.loads(path(omega).read_text())
    import torch

    torch.set_num_threads(1)
    task = BenchmarkTask(
        f"fixed-omega-{omega:g}-B-0.25", omega=omega, correction_bound=0.25
    )
    answer = spectral_score_weight_matrix(task, POINT, whiten=True)
    score_weight = spectral_score_weight_matrix(task, POINT, whiten=False)
    records = []
    for seed in SEEDS:
        model, trace = train_spectral_power_score(
            task, POINT, bottleneck_dim=3, n_steps=600, batch_size=64, seed=seed
        )
        encoder = model.encoder.weight.detach().numpy().astype(float)
        head = model.head.weight.detach().numpy().astype(float)
        composite = encoder.T @ head.T
        certificate = analytic_linear_score_certificate(encoder, score_weight)
        angles = np.degrees(subspace_angles(encoder.T, answer))
        record = {
            "seed": seed,
            "mean_last_100_loss": float(np.mean(trace.losses[-100:])),
            "analytic_information_fraction_lower_bound": certificate.information_fraction_lower_bound,
            "linear_effective_information": certificate.linear_effective_information,
            "full_effective_information": certificate.full_effective_information,
            "minimum_residual_eigenvalue": certificate.minimum_residual_eigenvalue,
            "composite_relative_frobenius_error": float(
                np.linalg.norm(composite - answer) / np.linalg.norm(answer)
            ),
            "maximum_principal_angle_degrees": float(np.max(angles)),
        }
        records.append(record)
        print(
            f"omega={omega:g} seed={seed}: "
            f"q_lower={record['analytic_information_fraction_lower_bound']:.6f} "
            f"angle={record['maximum_principal_angle_degrees']:.4f}",
            flush=True,
        )
    checks = {
        "all_q_lower_at_least_80pct": all(
            record["analytic_information_fraction_lower_bound"] >= 0.80
            for record in records
        ),
        "all_residuals_psd": all(
            record["minimum_residual_eigenvalue"] >= -1e-8
            for record in records
        ),
        "all_composite_errors_below_5pct": all(
            record["composite_relative_frobenius_error"] < 0.05
            for record in records
        ),
        "all_maximum_angles_below_5deg": all(
            record["maximum_principal_angle_degrees"] < 5.0
            for record in records
        ),
    }
    result = {
        "experiment": "16_cross_omega_spectral_encoder",
        "omega": omega,
        "records": records,
        "mean_analytic_q_lower_bound": float(
            np.mean([record["analytic_information_fraction_lower_bound"] for record in records])
        ),
        "minimum_analytic_q_lower_bound": float(
            min(record["analytic_information_fraction_lower_bound"] for record in records)
        ),
        "checks": checks,
        "pass": all(checks.values()),
    }
    path(omega).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def aggregate() -> dict:
    cells = [json.loads(path(omega).read_text()) for omega in OMEGAS]
    gates = {
        "G-16-1": {
            "pass": all(cell["checks"]["all_q_lower_at_least_80pct"] for cell in cells),
            "criterion": "all 25 analytic q lower bounds are at least 0.80",
        },
        "G-16-2": {
            "pass": all(cell["checks"]["all_residuals_psd"] for cell in cells),
            "criterion": "all full-minus-induced residual Fisher matrices are PSD",
        },
        "G-16-3": {
            "pass": all(cell["checks"]["all_composite_errors_below_5pct"] for cell in cells),
            "criterion": "all composite whitened-score errors are below 5%",
        },
        "G-16-4": {
            "pass": all(cell["checks"]["all_maximum_angles_below_5deg"] for cell in cells),
            "criterion": "all sufficient-subspace angles are below 5 degrees",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    all_records = [record for cell in cells for record in cell["records"]]
    report = {
        "experiment": "16_cross_omega_spectral_encoder_aggregate",
        "cells": cells,
        "minimum_q_lower_bound_across_25": float(
            min(record["analytic_information_fraction_lower_bound"] for record in all_records)
        ),
        "maximum_subspace_angle_across_25_degrees": float(
            max(record["maximum_principal_angle_degrees"] for record in all_records)
        ),
        "gates": gates,
        "pass": passed,
        "disposition": (
            "physics_aligned_encoder_generalizes_across_fixed_omega_grid"
            if passed
            else "physics_aligned_encoder_requires_cross_omega_iteration"
        ),
    }
    (RESULTS / "16_cross_omega_spectral_encoder.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# Experiment 16 — cross-omega spectral encoder",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| omega | mean analytic q lower | minimum q lower | status |",
        "|---:|---:|---:|:---:|",
    ]
    for cell in cells:
        lines.append(
            f"| {cell['omega']:g} | {cell['mean_analytic_q_lower_bound']:.6f} | "
            f"{cell['minimum_analytic_q_lower_bound']:.6f} | "
            f"{'PASS' if cell['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            f"Minimum across 25 runs: `{report['minimum_q_lower_bound_across_25']:.6f}`.",
            f"Maximum subspace angle: `{report['maximum_subspace_angle_across_25_degrees']:.6f}°`.",
            "",
        ]
    )
    (RESULTS / "16_report.md").write_text("\n".join(lines))
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--omega", type=float)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        return 0 if aggregate()["pass"] else 1
    if args.omega is None:
        parser.error("provide --omega or --aggregate")
    run_omega(args.omega, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
