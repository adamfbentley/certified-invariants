"""Experiment 01b — summary retention of the full efficient score.

This is a local, fixed-omega experiment at zero correction amplitude. The
nuisance tangent space contains log amplitude and correction coefficient;
omega is fixed per cell to avoid the Davies boundary.

Preregistered gates:

G-01b-1 data processing
    The cross-fitted variational information estimate for the log-width
    ladder does not exceed exact full efficient information by more than
    three SEM.

G-01b-2 nonnegative signal
    The mean variational estimate is positive at every omega cell.

G-01b-3 regression adequacy
    Held-out score cross-moment and prediction-squared information agree
    within 10% at every cell. This checks that conditional-score regression
    error is small enough for the variational lower bound to be informative.

The primary quantity is a lower bound on how much of the *full efficient
score direction* is recoverable from widths. It is not silently relabeled as
the full induced semiparametric Fisher information.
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
    efficient_score_coefficients,
    induced_fisher_cross_moment,
    induced_fisher_from_conditional_scores,
    variational_information_lower_bound,
)
from certinv.structured import (  # noqa: E402
    LogCorrectionParameters,
    fisher_information_design,
    reference_wavenumber,
    sample_modes,
    score_modes,
)


OMEGAS = (0.3, 0.5, 1.0, 1.5, 2.5)
N_REPLICATES = 5
N_SAMPLES = 30_000
POLYNOMIAL_DEGREE = 8
FOLDS = 5
RESULTS = ROOT / "results"


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values)
    return {
        "mean": float(array.mean()),
        "sem": float(array.std(ddof=1) / np.sqrt(array.size)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def run_replicate(omega: float, replicate: int) -> dict[str, float]:
    params = LogCorrectionParameters(alpha=0.5, correction=0.0, omega=omega)
    full_fisher = fisher_information_design(DESIGN, params)[:3, :3]
    coefficients = efficient_score_coefficients(
        full_fisher, target=0, nuisances=(1, 2)
    )
    rng = np.random.default_rng(100_000 + int(1_000 * omega) + replicate)
    k_ref = reference_wavenumber(DESIGN)
    cross_total = 0.0
    prediction_total = 0.0
    variational_total = 0.0

    # Independence across lattice sizes means conditional efficient-score
    # contributions can be fit one dimension at a time and their information
    # added. This is more stable than estimating a nearly singular 3x3
    # induced Fisher matrix and then subtracting a Schur complement.
    for position, L in enumerate(DESIGN):
        modes = sample_modes(L, params, rng, k_ref=k_ref, n=N_SAMPLES)
        scores = score_modes(modes, L, params, k_ref=k_ref)[:, :3]
        efficient_score = (scores @ coefficients)[:, None]
        width = 2.0 * np.sum(np.abs(modes) ** 2, axis=1) / int(L) ** 2
        log_width = np.log(width)
        standardized = (log_width - log_width.mean()) / log_width.std()
        features = np.column_stack(
            [standardized**degree for degree in range(1, POLYNOMIAL_DEGREE + 1)]
        )
        predictions = cross_fitted_linear_conditional_scores(
            features,
            efficient_score,
            folds=FOLDS,
            seed=200_000 + replicate * 100 + position,
            ridge=1e-5,
        )
        cross_total += float(
            induced_fisher_cross_moment(predictions, efficient_score)[0, 0]
        )
        prediction_total += float(
            induced_fisher_from_conditional_scores(predictions)[0, 0]
        )
        variational_total += float(
            variational_information_lower_bound(predictions, efficient_score)[0, 0]
        )

    full_effective = effective_information(full_fisher, target=0, nuisances=(1, 2))
    return {
        "full_effective_information": full_effective,
        "cross_moment_information": cross_total,
        "prediction_squared_information": prediction_total,
        "variational_information_lower_bound": variational_total,
        "efficient_score_retention_lower_bound": variational_total / full_effective,
    }


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    cells = {}
    for omega in OMEGAS:
        replicates = [run_replicate(omega, replicate) for replicate in range(N_REPLICATES)]
        cell = {
            "full_effective_information": replicates[0]["full_effective_information"],
            "cross_moment_information": summarize(
                [replicate["cross_moment_information"] for replicate in replicates]
            ),
            "prediction_squared_information": summarize(
                [replicate["prediction_squared_information"] for replicate in replicates]
            ),
            "variational_information_lower_bound": summarize(
                [
                    replicate["variational_information_lower_bound"]
                    for replicate in replicates
                ]
            ),
            "efficient_score_retention_lower_bound": summarize(
                [
                    replicate["efficient_score_retention_lower_bound"]
                    for replicate in replicates
                ]
            ),
            "replicates": replicates,
        }
        cells[str(omega)] = cell
        print(
            f"omega={omega:g}: full={cell['full_effective_information']:.4f} "
            f"summary_LB={cell['variational_information_lower_bound']['mean']:.4f} "
            f"retention_LB={cell['efficient_score_retention_lower_bound']['mean']:.4f}",
            flush=True,
        )

    data_processing = all(
        cell["variational_information_lower_bound"]["mean"]
        <= cell["full_effective_information"]
        + 3.0 * cell["variational_information_lower_bound"]["sem"]
        for cell in cells.values()
    )
    positive = all(
        cell["variational_information_lower_bound"]["mean"] > 0.0
        for cell in cells.values()
    )
    adequate = all(
        abs(
            cell["cross_moment_information"]["mean"]
            / cell["prediction_squared_information"]["mean"]
            - 1.0
        )
        < 0.10
        for cell in cells.values()
    )
    gates = {
        "G-01b-1": {"pass": bool(data_processing), "criterion": "summary lower bound <= full ceiling + 3 SEM"},
        "G-01b-2": {"pass": bool(positive), "criterion": "positive variational signal at every omega"},
        "G-01b-3": {"pass": bool(adequate), "criterion": "cross-moment and prediction-squared estimates agree within 10%"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "01b_summary_efficient_score_retention",
        "configuration": {
            "omega_fixed_per_cell": list(OMEGAS),
            "n_replicates": N_REPLICATES,
            "n_samples_per_L_per_replicate": N_SAMPLES,
            "polynomial_degree": POLYNOMIAL_DEGREE,
            "cross_fitting_folds": FOLDS,
            "nuisances": ["log_amplitude", "correction"],
            "correction_center": 0.0,
        },
        "cells": cells,
        "gates": gates,
        "pass": passed,
        "interpretation": (
            "Primary ratios are variational lower bounds on recovery of the "
            "full efficient score direction from the log-width ladder."
        ),
    }
    (RESULTS / "01b_summary_score_retention.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Experiment 01b — summary efficient-score retention",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| omega | full efficient information | summary variational LB | retention LB |",
        "|---:|---:|---:|---:|",
    ]
    for omega in OMEGAS:
        cell = cells[str(omega)]
        lines.append(
            f"| {omega:g} | {cell['full_effective_information']:.4f} | "
            f"{cell['variational_information_lower_bound']['mean']:.4f} ± "
            f"{cell['variational_information_lower_bound']['sem']:.4f} | "
            f"{cell['efficient_score_retention_lower_bound']['mean']:.4f} ± "
            f"{cell['efficient_score_retention_lower_bound']['sem']:.4f} |"
        )
    lines.extend(["", "The retention column is a lower bound, not a point estimate of global minimax headroom.", ""])
    (RESULTS / "01b_report.md").write_text("\n".join(lines), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
