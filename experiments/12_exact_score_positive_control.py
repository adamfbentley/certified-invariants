"""Experiment 12 — exact-score representation positive control.

At each fixed omega, the representation is the exact three-coordinate local
likelihood score itself.  It is locally sufficient and has population q=1.
The experiment therefore tests the certificate, nuisance Schur complement,
and uncertainty machinery at the known ceiling rather than testing a network.

Each cell uses eight independent 30,000-sample datasets. Gates: every mean is
PSD with >=99% valid bootstrap Schur complements; every q is within 5% of one;
every mean matrix is within 3% of exact Fisher; and at least four of five 95%
bootstrap intervals cover the exact effective information.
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
from certinv.certification import certify_score_arrays  # noqa: E402
from certinv.information import replicated_cross_moment_summary  # noqa: E402
from certinv.structured import reference_wavenumber, score_modes  # noqa: E402


OMEGAS = (0.3, 0.5, 1.0, 1.5, 2.5)
POINT = ParameterPoint(0.5, 0.0, 0.1)
RESULTS = ROOT / "results"


def tag(omega: float) -> str:
    return f"{omega:g}".replace(".", "p")


def cell_path(omega: float) -> pathlib.Path:
    return RESULTS / f"12_exact_score_omega{tag(omega)}.json"


def run_cell(omega: float, force: bool = False) -> dict:
    if omega not in OMEGAS:
        raise ValueError(f"omega must be one of {OMEGAS}")
    path = cell_path(omega)
    if path.exists() and not force:
        return json.loads(path.read_text())
    task = BenchmarkTask(
        f"fixed-omega-{omega:g}-B-0.25", omega=omega, correction_bound=0.25
    )
    params = POINT.to_model(omega=omega)
    k_ref = reference_wavenumber(task.design)
    certificates = []
    for replicate in range(8):
        batch = task.sample(
            POINT,
            n=30_000,
            seed=2_200_000 + 100_000 * OMEGAS.index(omega) + replicate,
        )
        scores = np.zeros((batch.sample_count, 3))
        for L, modes in batch.modes_by_size.items():
            scores += score_modes(modes, L, params, k_ref=k_ref)[:, :3]
        certificate = certify_score_arrays(
            scores,
            scores,
            task.fisher(POINT),
            POINT,
            omega=omega,
            seed=2_300_000 + 100 * OMEGAS.index(omega) + replicate,
        )
        certificates.append(certificate)
        print(
            f"omega={omega:g} replicate={replicate}: "
            f"q={certificate.information_fraction}",
            flush=True,
        )
    summary = replicated_cross_moment_summary(
        np.asarray([item.induced_cross_moment_fisher for item in certificates]),
        np.asarray([item.induced_prediction_fisher for item in certificates]),
        certificates[0].full_fisher,
        target=0,
        nuisances=(1, 2),
        bootstrap_draws=10_000,
        seed=2_400_000 + OMEGAS.index(omega),
    )
    full = certificates[0].full_fisher
    relative_fisher_error = float(
        np.linalg.norm(summary.cross_moment_mean - full) / np.linalg.norm(full)
    )
    interval_covers_exact = bool(
        summary.bootstrap_lower_95 is not None
        and summary.bootstrap_lower_95 <= summary.full_effective_information
        <= summary.bootstrap_upper_95
    )
    result = {
        "experiment": "12_exact_score_positive_control",
        "omega": omega,
        "population_information_fraction": 1.0,
        "replicates": 8,
        "samples_per_replicate": 30_000,
        "information_fraction": summary.information_fraction,
        "full_effective_information": summary.full_effective_information,
        "induced_effective_information": summary.induced_effective_information,
        "bootstrap_valid_fraction": summary.bootstrap_valid_fraction,
        "bootstrap_lower_95": summary.bootstrap_lower_95,
        "bootstrap_upper_95": summary.bootstrap_upper_95,
        "interval_covers_exact": interval_covers_exact,
        "mean_eigenvalues": summary.mean_eigenvalues.tolist(),
        "relative_fisher_matrix_error": relative_fisher_error,
        "relative_cross_prediction_disagreement": summary.relative_matrix_disagreement,
        "cell_checks": {
            "mean_psd": bool(np.min(summary.mean_eigenvalues) > 0.0),
            "bootstrap_valid_at_least_99pct": bool(
                summary.bootstrap_valid_fraction >= 0.99
            ),
            "q_within_5pct_of_one": bool(
                summary.information_fraction is not None
                and abs(summary.information_fraction - 1.0) <= 0.05
            ),
            "fisher_matrix_error_below_3pct": bool(relative_fisher_error < 0.03),
            "interval_covers_exact": interval_covers_exact,
        },
    }
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def aggregate() -> dict:
    cells = [json.loads(cell_path(omega).read_text()) for omega in OMEGAS]
    gates = {
        "G-12-1": {
            "pass": all(cell["cell_checks"]["mean_psd"] for cell in cells),
            "criterion": "all replicate-mean score matrices are positive definite",
        },
        "G-12-2": {
            "pass": all(
                cell["cell_checks"]["bootstrap_valid_at_least_99pct"]
                for cell in cells
            ),
            "criterion": "every cell has >=99% valid bootstrap Schur complements",
        },
        "G-12-3": {
            "pass": all(
                cell["cell_checks"]["q_within_5pct_of_one"] for cell in cells
            ),
            "criterion": "every estimated q lies within 5% of the exact value one",
        },
        "G-12-4": {
            "pass": all(
                cell["cell_checks"]["fisher_matrix_error_below_3pct"]
                for cell in cells
            ),
            "criterion": "every mean induced matrix is within 3% of exact Fisher",
        },
        "G-12-5": {
            "pass": sum(cell["interval_covers_exact"] for cell in cells) >= 4,
            "criterion": "at least 4/5 bootstrap 95% intervals cover exact Ieff",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "12_exact_score_positive_control_aggregate",
        "cells": cells,
        "gates": gates,
        "pass": passed,
        "disposition": (
            "certificate_pipeline_validated_at_known_ceiling"
            if passed
            else "near_ceiling_certificate_pipeline_requires_revision"
        ),
    }
    (RESULTS / "12_exact_score_positive_control.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# Experiment 12 — exact-score positive control",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| omega | estimated q | Fisher matrix error | bootstrap valid | covers exact |",
        "|---:|---:|---:|---:|:---:|",
    ]
    for cell in cells:
        lines.append(
            f"| {cell['omega']:g} | {cell['information_fraction']:.5f} | "
            f"{cell['relative_fisher_matrix_error']:.4f} | "
            f"{cell['bootstrap_valid_fraction']:.4f} | "
            f"{'yes' if cell['interval_covers_exact'] else 'no'} |"
        )
    lines.extend(["", f"Disposition: `{report['disposition']}`.", ""])
    (RESULTS / "12_report.md").write_text("\n".join(lines))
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
    run_cell(args.omega, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
