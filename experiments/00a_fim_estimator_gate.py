"""Experiment 00a — conditional-score estimator verification.

This implements the preregistered gates declared on 2026-07-08.  The
estimator is the Stage-0 coherence replacement for the inherited KDE route:
the analytic full-data score is regressed on a representation out of sample,
then induced information is estimated by the held-out cross moment
``E[E[s|T] s]``.

Gates:

G-00a-1 analytic recovery
    At the experiment sample size, relative error is below 5% for (a) one
    real Fourier component, a linear Gaussian functional with information
    g(k)^2/2, and (b) one mode power, a quadratic functional with information
    g(k)^2.

G-00a-2 null / no leakage
    A phase-only representation is independent of alpha.  Its signed
    cross-moment information estimate is consistent with zero within 3 SEM.

G-00a-3 data processing
    Thresholding mode power at its median is a strict coarsening.  Its
    estimated information must not exceed the full mode-power statistic by
    more than 3 combined SEM.  Its analytic information g(k)^2 log(2)^2 is
    also reported as a non-gating diagnostic.

Uncertainty protocol:
    Eight independent data/estimator replicates are used (>=5 training/data
    seeds and >=2 estimator seeds in the language of the original protocol).
    Every mean is accompanied by its between-replicate SEM.  A future learned
    encoder gate that flips within one SEM remains MARGINAL and must be
    replicated at doubled seed count; this experiment does not weaken that
    standing rule.

Outputs:
    results/00a_analytic.json
    results/00a_report.md
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certinv.information import (  # noqa: E402
    cross_fitted_linear_conditional_scores,
    induced_fisher_cross_moment,
)
from certinv.testbed import (  # noqa: E402
    SpectralParameters,
    k_grid,
    log_spectral_gradients,
    sample_modes,
    score_modes,
    spectrum,
)


L = 64
MODE_INDEX = 1
N_SAMPLES = 30_000
N_REPLICATES = 8
FOLDS = 5
PARAMS = SpectralParameters(alpha=0.5, correction_ratio=0.0, omega=1.0)
RESULTS = ROOT / "results"


def _estimate(representation: np.ndarray, score: np.ndarray, seed: int) -> float:
    predictions = cross_fitted_linear_conditional_scores(
        representation,
        score,
        folds=FOLDS,
        seed=seed,
    )
    return float(induced_fisher_cross_moment(predictions, score)[0, 0])


def run_replicate(seed: int) -> dict[str, float]:
    rng = np.random.default_rng(10_000 + seed)
    _, k = k_grid(L)
    modes = sample_modes(L, PARAMS, rng, n=N_SAMPLES)
    alpha_score = score_modes(modes, L, PARAMS)[:, 0:1]

    selected = modes[:, MODE_INDEX]
    variance = L * spectrum(k, PARAMS)[MODE_INDEX]
    real_component = selected.real
    normalized_power = np.abs(selected) ** 2 / variance
    phase = np.angle(selected)

    # A quadratic feature expansion does not change the sigma-field of the
    # real-valued linear summary; it lets the linear score regressor express
    # the exact Gaussian conditional score.
    linear_features = np.column_stack((real_component, real_component**2))
    quadratic_features = normalized_power[:, None]
    phase_features = np.column_stack((np.cos(phase), np.sin(phase)))
    coarse_features = (normalized_power > np.log(2.0)).astype(float)[:, None]

    split_seed = 20_000 + seed
    return {
        "linear": _estimate(linear_features, alpha_score, split_seed),
        "quadratic": _estimate(quadratic_features, alpha_score, split_seed + 1),
        "phase_null": _estimate(phase_features, alpha_score, split_seed + 2),
        "coarse_binary": _estimate(coarse_features, alpha_score, split_seed + 3),
    }


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "sem": float(array.std(ddof=1) / np.sqrt(array.size)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    _, k = k_grid(L)
    alpha_gradient = log_spectral_gradients(k, PARAMS)[MODE_INDEX, 0]
    analytic = {
        "linear": float(alpha_gradient**2 / 2.0),
        "quadratic": float(alpha_gradient**2),
        "phase_null": 0.0,
        "coarse_binary": float(alpha_gradient**2 * np.log(2.0) ** 2),
    }

    replicates = [run_replicate(seed) for seed in range(N_REPLICATES)]
    summary = {
        name: summarize([replicate[name] for replicate in replicates])
        for name in analytic
    }
    relative_errors = {
        name: abs(summary[name]["mean"] / analytic[name] - 1.0)
        for name in ("linear", "quadratic", "coarse_binary")
    }

    gate_1 = all(relative_errors[name] < 0.05 for name in ("linear", "quadratic"))
    null_sem = summary["phase_null"]["sem"]
    gate_2 = abs(summary["phase_null"]["mean"]) < 3.0 * null_sem
    combined_sem = float(
        np.hypot(summary["coarse_binary"]["sem"], summary["quadratic"]["sem"])
    )
    gate_3 = (
        summary["coarse_binary"]["mean"]
        <= summary["quadratic"]["mean"] + 3.0 * combined_sem
    )

    report = {
        "experiment": "00a_conditional_score_estimator_gate",
        "configuration": {
            "L": L,
            "mode_index_zero_based": MODE_INDEX,
            "k": float(k[MODE_INDEX]),
            "n_samples_per_replicate": N_SAMPLES,
            "n_independent_replicates": N_REPLICATES,
            "cross_fitting_folds": FOLDS,
            "parameters": {
                "alpha": PARAMS.alpha,
                "log_amplitude": PARAMS.log_amplitude,
                "correction_ratio": PARAMS.correction_ratio,
                "omega_fixed": PARAMS.omega,
            },
        },
        "analytic_information": analytic,
        "replicates": replicates,
        "estimates": summary,
        "relative_errors": relative_errors,
        "gates": {
            "G-00a-1": {
                "pass": bool(gate_1),
                "criterion": "linear and quadratic relative error < 5%",
            },
            "G-00a-2": {
                "pass": bool(gate_2),
                "criterion": "absolute phase-null mean < 3 SEM",
            },
            "G-00a-3": {
                "pass": bool(gate_3),
                "criterion": "coarse information <= fine information + 3 combined SEM",
            },
        },
        "pass": bool(gate_1 and gate_2 and gate_3),
    }
    (RESULTS / "00a_analytic.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    gate_lines = []
    for gate, result in report["gates"].items():
        gate_lines.append(
            f"| {gate} | {result['criterion']} | "
            f"{'PASS' if result['pass'] else 'FAIL'} |"
        )
    estimate_lines = []
    for name, stats in summary.items():
        estimate_lines.append(
            f"| {name} | {analytic[name]:.6f} | "
            f"{stats['mean']:.6f} ± {stats['sem']:.6f} |"
        )
    markdown = "\n".join(
        [
            "# Experiment 00a — conditional-score estimator gate",
            "",
            f"Overall: **{'PASS' if report['pass'] else 'FAIL'}**",
            "",
            "| gate | criterion | outcome |",
            "|---|---|---|",
            *gate_lines,
            "",
            "| representation | analytic information | estimate (mean ± SEM) |",
            "|---|---:|---:|",
            *estimate_lines,
            "",
            "The estimates use independent data replicates and held-out cross-moment "
            "conditional-score evaluation. The phase statistic is the no-leakage "
            "control; the binary statistic is a deterministic coarsening of mode power.",
            "",
            "## Post-hoc notes",
            "",
            "None.",
            "",
        ]
    )
    (RESULTS / "00a_report.md").write_text(markdown, encoding="utf-8")
    print(json.dumps(report["gates"], indent=2))
    print(f"overall pass={report['pass']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
