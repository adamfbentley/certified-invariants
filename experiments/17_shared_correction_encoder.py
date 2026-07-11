"""Experiment 17 — one encoder shared across the correction interval.

At fixed omega=1, train a single rank-three spectral-power encoder with three
point-specific score heads at b={-0.25,0,0.25}. The encoder always normalizes
power at the fixed b=0 reference and never receives the true b. Evaluate its
analytic linear-readout information lower bound on the denser grid
b={-0.25,-0.125,0,0.125,0.25}; the two interior half-steps are held out.

Gates across five seeds and all 25 evaluations: q lower bound >=0.80; Fisher
residual PSD; held-out q >=0.80; finite training; worst-q seed CV <5%.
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
TRAINING_B = (-0.25, 0.0, 0.25)
EVALUATION_B = (-0.25, -0.125, 0.0, 0.125, 0.25)
HELD_OUT_B = (-0.125, 0.125)
SEEDS = tuple(range(5))
RESULTS = ROOT / "results"


def path(seed: int) -> pathlib.Path:
    return RESULTS / f"17_shared_correction_seed{seed}.json"


def variance_ratio(point: ParameterPoint) -> np.ndarray:
    """Return Var_theta(mode) / Var_reference(mode) in feature order."""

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
    training_points = tuple(ParameterPoint(0.5, 0.0, b) for b in TRAINING_B)
    model, trace = train_shared_spectral_power_score(
        TASK,
        REFERENCE,
        training_points,
        bottleneck_dim=3,
        n_steps=600,
        batch_size_per_point=64,
        seed=seed,
    )
    encoder = model.encoder.weight.detach().numpy().astype(float)
    base_score_weight = spectral_score_weight_matrix(TASK, REFERENCE, whiten=False)
    evaluations = []
    for b in EVALUATION_B:
        point = ParameterPoint(0.5, 0.0, b)
        ratio = variance_ratio(point)
        # Centered reference-normalized powers have covariance diag(ratio^2),
        # while the score coefficient on those centered features is G/ratio.
        certificate = analytic_linear_score_certificate(
            encoder,
            base_score_weight / ratio[:, None],
            feature_covariance=ratio**2,
        )
        evaluations.append(
            {
                "correction": b,
                "held_out": b in HELD_OUT_B,
                "analytic_information_fraction_lower_bound": certificate.information_fraction_lower_bound,
                "linear_effective_information": certificate.linear_effective_information,
                "full_effective_information": certificate.full_effective_information,
                "minimum_residual_eigenvalue": certificate.minimum_residual_eigenvalue,
            }
        )
    result = {
        "experiment": "17_shared_correction_encoder",
        "seed": seed,
        "training_b": list(TRAINING_B),
        "evaluation_b": list(EVALUATION_B),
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
        "G-17-1": {
            "pass": all(np.isfinite(record["mean_last_100_loss"]) for record in records),
            "criterion": "five finite training runs",
        },
        "G-17-2": {
            "pass": all(
                item["analytic_information_fraction_lower_bound"] >= 0.80
                for item in evaluations
            ),
            "criterion": "all 25 analytic q lower bounds are at least 0.80",
        },
        "G-17-3": {
            "pass": all(
                item["minimum_residual_eigenvalue"] >= -1e-8
                for item in evaluations
            ),
            "criterion": "all full-minus-induced Fisher residuals are PSD",
        },
        "G-17-4": {
            "pass": all(
                item["analytic_information_fraction_lower_bound"] >= 0.80
                for item in evaluations
                if item["held_out"]
            ),
            "criterion": "all held-out half-step q lower bounds are at least 0.80",
        },
        "G-17-5": {
            "pass": worst_cv < 0.05,
            "criterion": "seed CV of worst-cell q is below 5%",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    by_b = []
    for b in EVALUATION_B:
        values = np.asarray(
            [
                item["analytic_information_fraction_lower_bound"]
                for item in evaluations
                if item["correction"] == b
            ]
        )
        by_b.append(
            {
                "correction": b,
                "held_out": b in HELD_OUT_B,
                "mean_q_lower_bound": float(values.mean()),
                "sem_q_lower_bound": float(values.std(ddof=1) / np.sqrt(values.size)),
                "minimum_q_lower_bound": float(values.min()),
            }
        )
    report = {
        "experiment": "17_shared_correction_encoder_aggregate",
        "cells": by_b,
        "minimum_q_lower_bound_across_25": float(
            min(item["analytic_information_fraction_lower_bound"] for item in evaluations)
        ),
        "worst_q_seed_cv": worst_cv,
        "gates": gates,
        "pass": passed,
        "disposition": (
            "shared_encoder_certified_across_correction_interval"
            if passed
            else "shared_encoder_fails_correction_robustness_gate"
        ),
    }
    (RESULTS / "17_shared_correction_encoder.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# Experiment 17 — shared correction-class encoder",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| b | held out | mean q lower ± SEM | minimum |",
        "|---:|:---:|---:|---:|",
    ]
    for cell in by_b:
        lines.append(
            f"| {cell['correction']:g} | {'yes' if cell['held_out'] else 'no'} | "
            f"{cell['mean_q_lower_bound']:.6f} ± {cell['sem_q_lower_bound']:.6f} | "
            f"{cell['minimum_q_lower_bound']:.6f} |"
        )
    lines.extend(
        [
            "",
            f"Minimum across 25 evaluations: `{report['minimum_q_lower_bound_across_25']:.6f}`.",
            f"Worst-cell seed CV: `{worst_cv:.6f}`.",
            "",
        ]
    )
    (RESULTS / "17_report.md").write_text("\n".join(lines))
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
