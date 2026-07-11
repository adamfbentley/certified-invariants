"""Experiment 10 — replicated resolution audit for Experiment-08 failures.

The trained configuration and failed seed are reproduced exactly.  Only the
certificate budget changes: eight independent 30,000-sample datasets are
averaged, matching the preregistered replication logic used in Experiment 02c.

Each cell passes only if the replicate-mean cross moment is positive definite,
at least 90% of 10,000 bootstrap replicate means have valid Schur complements,
there is no data-processing violation, and mean matrix disagreement is <10%.
No omega-specific training or seed replacement is permitted.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from certinv.benchmark import BenchmarkTask, ParameterPoint  # noqa: E402
from certinv.certification import certify_raw_representation  # noqa: E402
from certinv.information import replicated_cross_moment_summary  # noqa: E402
from certinv.training import train_raw_score  # noqa: E402


FAILED_CELLS = ((0.3, 2), (1.5, 1), (2.5, 0))
POINT = ParameterPoint(0.5, 0.0, 0.1)
RESULTS = ROOT / "results"


def tag(omega: float) -> str:
    return f"{omega:g}".replace(".", "p")


def cell_path(omega: float) -> pathlib.Path:
    return RESULTS / f"10_resolution_omega{tag(omega)}.json"


def run_cell(omega: float, seed: int, force: bool = False) -> dict:
    if (omega, seed) not in FAILED_CELLS:
        raise ValueError(f"cell must be one of {FAILED_CELLS}")
    path = cell_path(omega)
    if path.exists() and not force:
        return json.loads(path.read_text())
    import torch

    torch.set_num_threads(1)
    task = BenchmarkTask(
        f"fixed-omega-{omega:g}-B-0.25", omega=omega, correction_bound=0.25
    )
    model, trace = train_raw_score(
        task,
        POINT,
        bottleneck_dim=3,
        n_steps=600,
        batch_size=64,
        seed=seed,
    )
    certificates = []
    for replicate in range(8):
        certificate = certify_raw_representation(
            model,
            task,
            POINT,
            n=30_000,
            seed=2_000_000 + 100_000 * FAILED_CELLS.index((omega, seed)) + replicate,
        )
        certificates.append(certificate)
        print(
            f"omega={omega:g} replicate={replicate}: "
            f"q={certificate.information_fraction} "
            f"eig={certificate.minimum_induced_eigenvalue:.6g}",
            flush=True,
        )
    summary = replicated_cross_moment_summary(
        np.asarray([item.induced_cross_moment_fisher for item in certificates]),
        np.asarray([item.induced_prediction_fisher for item in certificates]),
        certificates[0].full_fisher,
        target=0,
        nuisances=(1, 2),
        bootstrap_draws=10_000,
        seed=2_100_000 + FAILED_CELLS.index((omega, seed)),
    )
    gates = {
        "mean_positive_definite": bool(np.min(summary.mean_eigenvalues) > 0.0),
        "bootstrap_valid_fraction_at_least_90pct": bool(
            summary.bootstrap_valid_fraction >= 0.90
        ),
        "no_data_processing_violation": not summary.data_processing_violation,
        "matrix_disagreement_below_10pct": bool(
            summary.relative_matrix_disagreement < 0.10
        ),
    }
    passed = all(gates.values())
    result = {
        "experiment": "10_failed_seed_resolution",
        "omega": omega,
        "failed_experiment_08_seed": seed,
        "training_configuration": {
            "steps": 600,
            "batch_size": 64,
            "bottleneck_dim": 3,
            "mean_last_100_loss": float(np.mean(trace.losses[-100:])),
        },
        "certificate_configuration": {
            "independent_replicates": 8,
            "samples_per_replicate": 30_000,
            "bootstrap_draws": 10_000,
        },
        "replicate_information_fractions": [
            item.information_fraction for item in certificates
        ],
        "replicate_minimum_eigenvalues": [
            item.minimum_induced_eigenvalue for item in certificates
        ],
        "mean_eigenvalues": summary.mean_eigenvalues.tolist(),
        "full_effective_information": summary.full_effective_information,
        "induced_effective_information": summary.induced_effective_information,
        "information_fraction": summary.information_fraction,
        "bootstrap_valid_fraction": summary.bootstrap_valid_fraction,
        "bootstrap_invalid_count": summary.bootstrap_invalid_count,
        "bootstrap_median": summary.bootstrap_median,
        "bootstrap_lower_95": summary.bootstrap_lower_95,
        "bootstrap_upper_95": summary.bootstrap_upper_95,
        "relative_matrix_disagreement": summary.relative_matrix_disagreement,
        "gates": gates,
        "pass": passed,
        "disposition": "RESOLVED_AS_FINITE_SAMPLE" if passed else "REMAINS_UNRESOLVED",
    }
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def aggregate() -> dict:
    cells = [json.loads(cell_path(omega).read_text()) for omega, _ in FAILED_CELLS]
    passed = all(cell["pass"] for cell in cells)
    result = {
        "experiment": "10_failed_seed_resolution_aggregate",
        "resolved_cells": [cell["omega"] for cell in cells if cell["pass"]],
        "unresolved_cells": [cell["omega"] for cell in cells if not cell["pass"]],
        "all_failed_seeds_resolved": passed,
        "pass": passed,
        "claim_disposition": (
            "failed_seed_models_resolved_at_tier2_without_rewriting_tier1_failure"
            if passed
            else "failed_seed_models_remain_uncertified"
        ),
    }
    (RESULTS / "10_failed_seed_resolution.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    lines = [
        "# Experiment 10 — failed-seed certificate resolution",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| omega | bootstrap valid | information fraction | disposition |",
        "|---:|---:|---:|:---|",
    ]
    for cell in cells:
        lines.append(
            f"| {cell['omega']:g} | {cell['bootstrap_valid_fraction']:.4f} | "
            f"{cell['information_fraction']} | {cell['disposition']} |"
        )
    lines.extend(["", f"Claim disposition: `{result['claim_disposition']}`.", ""])
    (RESULTS / "10_report.md").write_text("\n".join(lines))
    print(json.dumps(result, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--omega", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        return 0 if aggregate()["pass"] else 1
    if args.omega is None or args.seed is None:
        parser.error("provide --omega and --seed, or --aggregate")
    run_cell(args.omega, args.seed, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
