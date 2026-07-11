"""Experiment 01c — induced summary Fisher matrix and Schur complement.

At zero correction and fixed omega, estimate the induced Fisher matrix of the
seven log-width summaries for parameters (alpha, log amplitude, correction).
Each lattice size is independent and its one-dimensional conditional scores
are cross-fitted separately. The primary matrix uses the held-out cross moment
E[E[s|T]s^T], which is null-unbiased; prediction-squared information is a
regression diagnostic.

Preregistered gates:

G-01c-1 mean PSD
    The replicate-mean cross-moment matrix is positive definite in every cell.
G-01c-2 data processing
    Its nuisance-adjusted alpha information does not exceed the exact full
    effective information.
G-01c-3 regression consistency
    Cross-moment and prediction-squared matrices differ by <10% in relative
    Frobenius norm.
G-01c-4 bootstrap stability
    At least 90% of replicate bootstrap means have a valid nonnegative Schur
    complement.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certinv.baselines import DESIGN  # noqa: E402
from certinv.information import (  # noqa: E402
    cross_fitted_linear_conditional_scores,
    effective_information,
    induced_fisher_cross_moment,
    induced_fisher_from_conditional_scores,
)
from certinv.structured import (  # noqa: E402
    LogCorrectionParameters,
    fisher_information_design,
    reference_wavenumber,
    sample_modes,
    score_modes,
)


OMEGAS = (0.3, 0.5, 1.0, 1.5, 2.5)
N_REPLICATES = 8
N_SAMPLES = 40_000
POLYNOMIAL_DEGREE = 8
FOLDS = 5
BOOTSTRAPS = 5_000
RESULTS = ROOT / "results"


def run_replicate(omega: float, replicate: int) -> tuple[np.ndarray, np.ndarray]:
    params = LogCorrectionParameters(alpha=0.5, correction=0.0, omega=omega)
    rng = np.random.default_rng(300_000 + int(1_000 * omega) + replicate)
    k_ref = reference_wavenumber(DESIGN)
    cross_total = np.zeros((3, 3))
    prediction_total = np.zeros((3, 3))
    for position, L in enumerate(DESIGN):
        modes = sample_modes(L, params, rng, k_ref=k_ref, n=N_SAMPLES)
        scores = score_modes(modes, L, params, k_ref=k_ref)[:, :3]
        width = 2.0 * np.sum(np.abs(modes) ** 2, axis=1) / int(L) ** 2
        log_width = np.log(width)
        standardized = (log_width - log_width.mean()) / log_width.std()
        features = np.column_stack(
            [standardized**degree for degree in range(1, POLYNOMIAL_DEGREE + 1)]
        )
        predictions = cross_fitted_linear_conditional_scores(
            features,
            scores,
            folds=FOLDS,
            seed=400_000 + replicate * 100 + position,
            ridge=1e-5,
        )
        cross_total += induced_fisher_cross_moment(predictions, scores)
        prediction_total += induced_fisher_from_conditional_scores(predictions)
    return cross_total, prediction_total


def bootstrap_effective(matrices: np.ndarray, *, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    values = []
    invalid = 0
    for _ in range(BOOTSTRAPS):
        sample = matrices[rng.integers(0, matrices.shape[0], matrices.shape[0])]
        matrix = sample.mean(axis=0)
        try:
            values.append(effective_information(matrix, target=0, nuisances=(1, 2)))
        except ValueError:
            invalid += 1
    array = np.asarray(values)
    return {
        "valid_fraction": len(values) / BOOTSTRAPS,
        "invalid_count": invalid,
        "median": float(np.median(array)) if len(array) else None,
        "lower_95": float(np.quantile(array, 0.025)) if len(array) else None,
        "upper_95": float(np.quantile(array, 0.975)) if len(array) else None,
    }


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    cells = {}
    for omega in OMEGAS:
        pairs = [run_replicate(omega, replicate) for replicate in range(N_REPLICATES)]
        cross = np.asarray([pair[0] for pair in pairs])
        prediction = np.asarray([pair[1] for pair in pairs])
        cross_mean = cross.mean(axis=0)
        prediction_mean = prediction.mean(axis=0)
        params = LogCorrectionParameters(alpha=0.5, correction=0.0, omega=omega)
        full = fisher_information_design(DESIGN, params)[:3, :3]
        full_effective = effective_information(full, target=0, nuisances=(1, 2))
        induced_effective = effective_information(
            cross_mean, target=0, nuisances=(1, 2)
        )
        bootstrap = bootstrap_effective(cross, seed=500_000 + int(1_000 * omega))
        relative_matrix_difference = float(
            np.linalg.norm(cross_mean - prediction_mean) / np.linalg.norm(cross_mean)
        )
        cell = {
            "full_fisher": full.tolist(),
            "full_effective_information": full_effective,
            "cross_moment_matrices": cross.tolist(),
            "prediction_squared_matrices": prediction.tolist(),
            "cross_moment_mean": cross_mean.tolist(),
            "prediction_squared_mean": prediction_mean.tolist(),
            "cross_moment_eigenvalues": np.linalg.eigvalsh(cross_mean).tolist(),
            "induced_effective_information": induced_effective,
            "induced_information_fraction": induced_effective / full_effective,
            "local_rmse_scale_headroom": float(np.sqrt(full_effective / induced_effective)),
            "relative_matrix_difference": relative_matrix_difference,
            "bootstrap": bootstrap,
        }
        cells[str(omega)] = cell
        print(
            f"omega={omega:g}: Ieff_full={full_effective:.4f} "
            f"Ieff_summary={induced_effective:.4f} "
            f"fraction={cell['induced_information_fraction']:.4f} "
            f"headroom={cell['local_rmse_scale_headroom']:.3f} "
            f"bootstrap_valid={bootstrap['valid_fraction']:.3f}",
            flush=True,
        )

    mean_psd = all(min(cell["cross_moment_eigenvalues"]) > 0.0 for cell in cells.values())
    data_processing = all(
        cell["induced_effective_information"] <= cell["full_effective_information"]
        for cell in cells.values()
    )
    regression_consistency = all(
        cell["relative_matrix_difference"] < 0.10 for cell in cells.values()
    )
    bootstrap_stability = all(
        cell["bootstrap"]["valid_fraction"] >= 0.90 for cell in cells.values()
    )
    gates = {
        "G-01c-1": {"pass": bool(mean_psd), "criterion": "mean cross-moment matrix positive definite"},
        "G-01c-2": {"pass": bool(data_processing), "criterion": "summary effective information <= full"},
        "G-01c-3": {"pass": bool(regression_consistency), "criterion": "cross/prediction matrix difference < 10%"},
        "G-01c-4": {"pass": bool(bootstrap_stability), "criterion": ">=90% valid bootstrap Schur complements"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "01c_summary_induced_information",
        "configuration": {
            "omega_fixed_per_cell": list(OMEGAS),
            "n_replicates": N_REPLICATES,
            "n_samples_per_L_per_replicate": N_SAMPLES,
            "polynomial_degree": POLYNOMIAL_DEGREE,
            "cross_fitting_folds": FOLDS,
            "bootstrap_resamples": BOOTSTRAPS,
        },
        "cells": cells,
        "gates": gates,
        "pass": passed,
        "status": "PASS" if passed else "FAIL",
    }
    (RESULTS / "01c_summary_induced_information.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Experiment 01c — induced summary information",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| omega | full I_eff | summary I_eff | fraction | local RMSE-scale headroom | bootstrap 95% I_eff |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for omega in OMEGAS:
        cell = cells[str(omega)]
        boot = cell["bootstrap"]
        lines.append(
            f"| {omega:g} | {cell['full_effective_information']:.4f} | "
            f"{cell['induced_effective_information']:.4f} | "
            f"{cell['induced_information_fraction']:.4f} | "
            f"{cell['local_rmse_scale_headroom']:.3f} | "
            f"[{boot['lower_95']:.4f}, {boot['upper_95']:.4f}] |"
        )
    lines.extend(
        [
            "",
            "These are local, fixed-omega estimates at zero correction. The "
            "headroom column compares local information scales and is not the "
            "global Le Cam floor ratio preregistered for Experiment 01.",
            "",
        ]
    )
    (RESULTS / "01c_report.md").write_text("\n".join(lines), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
