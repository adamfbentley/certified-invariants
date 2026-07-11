"""Experiment 21 — deterministic pooled-score subspace oracle candidate.

Stack exact whitened local score operators over the full 5x5 alpha-by-b grid
in reference-normalized feature coordinates and take its leading left singular
vectors. Evaluate nested dimensions {3,6,9} with analytic information lower
bounds. This is the exact solution to a pooled Euclidean reconstruction
objective, not a proof of maximin-information optimality.

Gates: Fisher residuals PSD; nested q is monotone at every grid cell; the 9D
candidate clears q>=0.80 everywhere. Comparison with learned 9D is descriptive.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from certinv.benchmark import BenchmarkTask, ParameterPoint  # noqa: E402
from certinv.certification import analytic_linear_score_certificate  # noqa: E402
from certinv.learning import spectral_score_weight_matrix  # noqa: E402
from certinv.structured import reference_wavenumber, spectrum  # noqa: E402
from certinv.testbed import k_grid  # noqa: E402


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
REFERENCE = ParameterPoint(0.5, 0.0, 0.0)
ALPHAS = (0.35, 0.425, 0.5, 0.575, 0.65)
CORRECTIONS = (-0.25, -0.125, 0.0, 0.125, 0.25)
DIMENSIONS = (3, 6, 9)
RESULTS = ROOT / "results"


def variance_ratio(point: ParameterPoint) -> np.ndarray:
    k_ref = reference_wavenumber(TASK.design)
    reference_params = REFERENCE.to_model(omega=TASK.omega)
    params = point.to_model(omega=TASK.omega)
    blocks = []
    for L in TASK.design:
        _, k = k_grid(L)
        blocks.append(
            spectrum(k, params, k_ref=k_ref)
            / spectrum(k, reference_params, k_ref=k_ref)
        )
    return np.concatenate(blocks)


def main() -> int:
    base_score = spectral_score_weight_matrix(TASK, REFERENCE, whiten=False)
    fisher = TASK.fisher(REFERENCE)
    eigenvalues, eigenvectors = np.linalg.eigh(fisher)
    inverse_sqrt = eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T
    coordinates = [
        (alpha, correction)
        for alpha in ALPHAS
        for correction in CORRECTIONS
    ]
    ratios = {
        coordinate: variance_ratio(ParameterPoint(coordinate[0], 0.0, coordinate[1]))
        for coordinate in coordinates
    }
    pooled = np.column_stack(
        [
            (base_score / ratios[coordinate][:, None]) @ inverse_sqrt
            for coordinate in coordinates
        ]
    )
    left, singular_values, _ = np.linalg.svd(pooled, full_matrices=False)
    cells = []
    residuals_psd = True
    for coordinate in coordinates:
        alpha, correction = coordinate
        ratio = ratios[coordinate]
        q_by_dimension = {}
        for dimension in DIMENSIONS:
            encoder = left[:, :dimension].T
            certificate = analytic_linear_score_certificate(
                encoder,
                base_score / ratio[:, None],
                feature_covariance=ratio**2,
            )
            q_by_dimension[str(dimension)] = certificate.information_fraction_lower_bound
            residuals_psd &= certificate.minimum_residual_eigenvalue >= -1e-8
        cells.append(
            {
                "alpha": alpha,
                "correction": correction,
                "q_lower_by_dimension": q_by_dimension,
            }
        )
    summaries = []
    for dimension in DIMENSIONS:
        values = np.asarray(
            [cell["q_lower_by_dimension"][str(dimension)] for cell in cells]
        )
        summaries.append(
            {
                "dimension": dimension,
                "mean_q_lower": float(values.mean()),
                "minimum_q_lower": float(values.min()),
                "worst_coordinate": {
                    "alpha": cells[int(np.argmin(values))]["alpha"],
                    "correction": cells[int(np.argmin(values))]["correction"],
                },
            }
        )
    nested_monotone = all(
        all(
            cell["q_lower_by_dimension"][str(first)]
            <= cell["q_lower_by_dimension"][str(second)] + 1e-10
            for first, second in zip(DIMENSIONS[:-1], DIMENSIONS[1:])
        )
        for cell in cells
    )
    learned_9d = next(
        item
        for item in json.loads(
            (RESULTS / "19_robust_bottleneck_dimension.json").read_text()
        )["dimension_summaries"]
        if item["dimension"] == 9
    )
    oracle_9d = next(item for item in summaries if item["dimension"] == 9)
    gates = {
        "G-21-1": {
            "pass": bool(residuals_psd),
            "criterion": "all full-minus-induced Fisher residuals are PSD",
        },
        "G-21-2": {
            "pass": bool(nested_monotone),
            "criterion": "q is cellwise monotone over nested dimensions 3,6,9",
        },
        "G-21-3": {
            "pass": oracle_9d["minimum_q_lower"] >= 0.80,
            "criterion": "pooled 9D candidate clears the robust 80% gate",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "21_pooled_subspace_oracle",
        "objective": "pooled Euclidean reconstruction of exact whitened local score operators",
        "maximin_status": "candidate_not_proof",
        "singular_values_first_12": singular_values[:12].tolist(),
        "dimension_summaries": summaries,
        "cells": cells,
        "learned_9d_worst_q_lower": learned_9d["minimum_q_lower_across_125"],
        "pooled_oracle_9d_worst_q_lower": oracle_9d["minimum_q_lower"],
        "learned_minus_pooled_worst_q": (
            learned_9d["minimum_q_lower_across_125"] - oracle_9d["minimum_q_lower"]
        ),
        "gates": gates,
        "pass": passed,
    }
    (RESULTS / "21_pooled_subspace_oracle.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# Experiment 21 — pooled subspace oracle candidate",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| dimension | mean q lower | minimum q lower | worst cell |",
        "|---:|---:|---:|:---|",
    ]
    for item in summaries:
        lines.append(
            f"| {item['dimension']} | {item['mean_q_lower']:.6f} | "
            f"{item['minimum_q_lower']:.6f} | "
            f"({item['worst_coordinate']['alpha']}, {item['worst_coordinate']['correction']}) |"
        )
    lines.extend(
        [
            "",
            f"Learned 9D worst q: `{report['learned_9d_worst_q_lower']:.6f}`; "
            f"pooled candidate: `{report['pooled_oracle_9d_worst_q_lower']:.6f}`.",
            "",
            "This pooled SVD is an average-reconstruction answer key candidate, "
            "not a maximin-optimality theorem.",
            "",
        ]
    )
    (RESULTS / "21_report.md").write_text("\n".join(lines))
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
