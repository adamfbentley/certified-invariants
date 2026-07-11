"""Experiment 18 — one 3D encoder across the alpha-by-correction rectangle.

At omega=1, train one reference-normalized spectral encoder with point-specific
heads at the four (alpha,b) corners plus the center. Evaluate analytic linear-
readout information lower bounds on a 5x5 grid. The remaining 20 cells are
held out from training. Log amplitude need not be gridded: it rescales every
mode equally, leaving the centered-power score subspace unchanged exactly.

Gates across five seeds and 125 evaluations: q lower >=0.80; all Fisher
residuals PSD; all held-out q lower >=0.80; finite training; worst-q seed CV
<5%. Failure would establish a robust-compression dimensionality limit for a
three-coordinate bottleneck rather than trigger point-specific tuning.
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
from certinv.certification import analytic_linear_score_certificate  # noqa: E402
from certinv.learning import spectral_score_weight_matrix  # noqa: E402
from certinv.structured import reference_wavenumber, spectrum  # noqa: E402
from certinv.testbed import k_grid  # noqa: E402
from certinv.training import train_shared_spectral_power_score  # noqa: E402


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
REFERENCE = ParameterPoint(0.5, 0.0, 0.0)
TRAINING_COORDINATES = (
    (0.35, -0.25),
    (0.35, 0.25),
    (0.5, 0.0),
    (0.65, -0.25),
    (0.65, 0.25),
)
ALPHAS = (0.35, 0.425, 0.5, 0.575, 0.65)
CORRECTIONS = (-0.25, -0.125, 0.0, 0.125, 0.25)
SEEDS = tuple(range(5))
RESULTS = ROOT / "results"


def path(seed: int) -> pathlib.Path:
    return RESULTS / f"18_shared_rectangle_seed{seed}.json"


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


def run_seed(seed: int, force: bool = False) -> dict:
    if path(seed).exists() and not force:
        return json.loads(path(seed).read_text())
    import torch

    torch.set_num_threads(1)
    training_points = tuple(
        ParameterPoint(alpha, 0.0, correction)
        for alpha, correction in TRAINING_COORDINATES
    )
    model, trace = train_shared_spectral_power_score(
        TASK,
        REFERENCE,
        training_points,
        bottleneck_dim=3,
        n_steps=600,
        batch_size_per_point=32,
        seed=seed,
    )
    encoder = model.encoder.weight.detach().numpy().astype(float)
    base_score_weight = spectral_score_weight_matrix(TASK, REFERENCE, whiten=False)
    evaluations = []
    for alpha in ALPHAS:
        for correction in CORRECTIONS:
            point = ParameterPoint(alpha, 0.0, correction)
            ratio = variance_ratio(point)
            certificate = analytic_linear_score_certificate(
                encoder,
                base_score_weight / ratio[:, None],
                feature_covariance=ratio**2,
            )
            coordinate = (alpha, correction)
            evaluations.append(
                {
                    "alpha": alpha,
                    "correction": correction,
                    "held_out": coordinate not in TRAINING_COORDINATES,
                    "analytic_information_fraction_lower_bound": certificate.information_fraction_lower_bound,
                    "minimum_residual_eigenvalue": certificate.minimum_residual_eigenvalue,
                }
            )
    result = {
        "experiment": "18_shared_alpha_correction_encoder",
        "seed": seed,
        "training_coordinates": [list(item) for item in TRAINING_COORDINATES],
        "mean_last_100_loss": float(np.mean(trace.losses[-100:])),
        "evaluations": evaluations,
        "worst_q_lower_bound": float(
            min(item["analytic_information_fraction_lower_bound"] for item in evaluations)
        ),
        "worst_held_out_q_lower_bound": float(
            min(
                item["analytic_information_fraction_lower_bound"]
                for item in evaluations
                if item["held_out"]
            )
        ),
    }
    path(seed).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"seed={seed}: loss={result['mean_last_100_loss']:.5f} "
        f"worst_q={result['worst_q_lower_bound']:.6f}",
        flush=True,
    )
    return result


def aggregate() -> dict:
    records = [json.loads(path(seed).read_text()) for seed in SEEDS]
    evaluations = [item for record in records for item in record["evaluations"]]
    worst_by_seed = np.asarray([record["worst_q_lower_bound"] for record in records])
    worst_cv = float(worst_by_seed.std(ddof=1) / worst_by_seed.mean())
    gates = {
        "G-18-1": {
            "pass": all(np.isfinite(record["mean_last_100_loss"]) for record in records),
            "criterion": "five finite training runs",
        },
        "G-18-2": {
            "pass": all(
                item["analytic_information_fraction_lower_bound"] >= 0.80
                for item in evaluations
            ),
            "criterion": "all 125 analytic q lower bounds are at least 0.80",
        },
        "G-18-3": {
            "pass": all(
                item["minimum_residual_eigenvalue"] >= -1e-8
                for item in evaluations
            ),
            "criterion": "all full-minus-induced Fisher residuals are PSD",
        },
        "G-18-4": {
            "pass": all(
                item["analytic_information_fraction_lower_bound"] >= 0.80
                for item in evaluations
                if item["held_out"]
            ),
            "criterion": "all 100 held-out q lower bounds are at least 0.80",
        },
        "G-18-5": {
            "pass": worst_cv < 0.05,
            "criterion": "seed CV of worst-cell q is below 5%",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    grid = []
    for alpha in ALPHAS:
        for correction in CORRECTIONS:
            values = np.asarray(
                [
                    item["analytic_information_fraction_lower_bound"]
                    for item in evaluations
                    if item["alpha"] == alpha and item["correction"] == correction
                ]
            )
            grid.append(
                {
                    "alpha": alpha,
                    "correction": correction,
                    "training_anchor": (alpha, correction) in TRAINING_COORDINATES,
                    "mean_q_lower_bound": float(values.mean()),
                    "sem_q_lower_bound": float(values.std(ddof=1) / np.sqrt(values.size)),
                    "minimum_q_lower_bound": float(values.min()),
                }
            )
    worst = min(grid, key=lambda item: item["minimum_q_lower_bound"])
    report = {
        "experiment": "18_shared_alpha_correction_encoder_aggregate",
        "grid": grid,
        "minimum_q_lower_bound_across_125": float(
            min(item["analytic_information_fraction_lower_bound"] for item in evaluations)
        ),
        "worst_grid_cell": worst,
        "worst_q_seed_cv": worst_cv,
        "amplitude_invariance": (
            "exact: a0 changes all feature variances by one common factor and "
            "does not rotate the score/encoder subspaces"
        ),
        "gates": gates,
        "pass": passed,
        "disposition": (
            "three_dimensional_encoder_certified_over_alpha_correction_rectangle"
            if passed
            else "three_dimensional_robust_compression_limit_detected"
        ),
    }
    (RESULTS / "18_shared_alpha_correction_encoder.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# Experiment 18 — shared alpha/correction encoder",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        f"Minimum q lower bound across 125 evaluations: "
        f"`{report['minimum_q_lower_bound_across_125']:.6f}`.",
        f"Worst cell: alpha=`{worst['alpha']}`, b=`{worst['correction']}`, "
        f"minimum=`{worst['minimum_q_lower_bound']:.6f}`.",
        f"Worst-cell seed CV: `{worst_cv:.6f}`.",
        "",
        f"Disposition: `{report['disposition']}`.",
        "",
    ]
    (RESULTS / "18_report.md").write_text("\n".join(lines))
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        return 0 if aggregate()["pass"] else 1
    if args.seed is None:
        parser.error("provide --seed or --aggregate")
    run_seed(args.seed, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
