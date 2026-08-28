"""Experiment 23 — translate the robust answer key into simulation training.

Two-stage, explicitly answer-key-guided protocol for a shared 3D encoder:

1. optimize the exact 25-cell population smooth-worst q objective for 1500
   steps (same settings as Experiment 22);
2. copy that subspace into the spectral encoder, attach five point-specific
   heads, and jointly fit simulated exact scores for 600 steps while retaining
   the population robust loss. Encoder/head learning rates are 1e-4/1e-3.

The encoder therefore uses analytic supervision and must not be described as
simulation-only. Gates across five seeds: every final 25-cell q lower >=0.98;
all Fisher residuals PSD; robust-q degradation <=0.02; mean last-100 simulation
score MSE <0.05; worst-q seed CV <1%.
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
from certinv.learning import build_spectral_power_system, spectral_score_weight_matrix  # noqa: E402
from certinv.structured import reference_wavenumber, sample_modes, score_modes, spectrum  # noqa: E402
from certinv.testbed import field_from_modes, k_grid  # noqa: E402


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
REFERENCE = ParameterPoint(0.5, 0.0, 0.0)
TRAINING_COORDINATES = (
    (0.35, -0.25), (0.35, 0.25), (0.5, 0.0),
    (0.65, -0.25), (0.65, 0.25),
)
COORDINATES = tuple(
    (alpha, correction)
    for alpha in (0.35, 0.425, 0.5, 0.575, 0.65)
    for correction in (-0.25, -0.125, 0.0, 0.125, 0.25)
)
SEEDS = tuple(range(5))
RESULTS = ROOT / "results"


def path(seed: int) -> pathlib.Path:
    return RESULTS / f"23_answer_key_guided_seed{seed}.json"


def variance_ratio(point: ParameterPoint) -> np.ndarray:
    k_ref = reference_wavenumber(TASK.design)
    reference_params = REFERENCE.to_model(omega=TASK.omega)
    params = point.to_model(omega=TASK.omega)
    return np.concatenate(
        [
            spectrum(k_grid(L)[1], params, k_ref=k_ref)
            / spectrum(k_grid(L)[1], reference_params, k_ref=k_ref)
            for L in TASK.design
        ]
    )


def run_seed(seed: int, force: bool = False) -> dict:
    if path(seed).exists() and not force:
        return json.loads(path(seed).read_text())
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    base = spectral_score_weight_matrix(TASK, REFERENCE, whiten=False)
    fisher = TASK.fisher(REFERENCE)
    eigenvalues, eigenvectors = np.linalg.eigh(fisher)
    inverse_sqrt = eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T
    ratios = {
        coordinate: variance_ratio(ParameterPoint(coordinate[0], 0.0, coordinate[1]))
        for coordinate in COORDINATES
    }
    pooled = np.column_stack(
        [(base / ratios[c][:, None]) @ inverse_sqrt for c in COORDINATES]
    )
    left = np.linalg.svd(pooled, full_matrices=False)[0]

    # Stage 1: exact population subspace optimization in float64.
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(3_100_000 + seed)
    raw = torch.nn.Parameter(
        torch.from_numpy(left[:, :3] + 0.01 * rng.normal(size=(left.shape[0], 3)))
    )
    population_optimizer = torch.optim.Adam([raw], lr=0.02)
    population_cells = [
        (
            torch.from_numpy(ratios[c] ** 2),
            torch.from_numpy(base / ratios[c][:, None]),
        )
        for c in COORDINATES
    ]
    full_effective = TASK.effective_information(REFERENCE)

    def q_values(basis, cells):
        values = []
        for covariance, score in cells:
            weighted_basis = covariance[:, None] * basis
            var_z = basis.T @ weighted_basis
            cross = score.T @ weighted_basis
            induced = cross @ torch.linalg.pinv(var_z, hermitian=True) @ cross.T
            nuisance = induced[1:, 1:]
            effective = induced[0, 0] - induced[0, 1:] @ torch.linalg.pinv(
                nuisance, hermitian=True
            ) @ induced[1:, 0]
            values.append(effective / full_effective)
        return torch.stack(values)

    for _ in range(1_500):
        basis = torch.linalg.qr(raw, mode="reduced").Q
        q = q_values(basis, population_cells)
        loss = 0.01 * torch.logsumexp(-q / 0.01, dim=0)
        population_optimizer.zero_grad()
        loss.backward()
        population_optimizer.step()
    with torch.no_grad():
        population_basis = torch.linalg.qr(raw, mode="reduced").Q
        population_worst_q = float(torch.min(q_values(population_basis, population_cells)))
        population_basis_numpy = population_basis.numpy()

    # Stage 2: simulation score fitting with the exact robust objective retained.
    torch.set_default_dtype(torch.float32)
    model = build_spectral_power_system(
        TASK, REFERENCE, bottleneck_dim=3, output_dim=3, seed=seed
    )
    with torch.no_grad():
        model.encoder.weight.copy_(
            torch.from_numpy(population_basis_numpy.T.astype(np.float32))
        )
        model.encoder.bias.zero_()
    model.heads = nn.ModuleList([nn.Linear(3, 3) for _ in TRAINING_COORDINATES])
    optimizer = torch.optim.Adam(
        [
            {"params": model.encoder.parameters(), "lr": 1e-4},
            {"params": model.heads.parameters(), "lr": 1e-3},
        ]
    )
    ratio_cells32 = [
        (
            torch.from_numpy(ratios[c].astype(np.float32) ** 2),
            torch.from_numpy((base / ratios[c][:, None]).astype(np.float32)),
        )
        for c in COORDINATES
    ]
    simulation_rng = np.random.default_rng(seed + 3_200_000)
    k_ref = reference_wavenumber(TASK.design)
    training_points = [
        ParameterPoint(alpha, 0.0, correction)
        for alpha, correction in TRAINING_COORDINATES
    ]
    simulation_losses = []
    robust_losses = []
    for _ in range(600):
        point_losses = []
        for head, point in zip(model.heads, training_points):
            params = point.to_model(omega=TASK.omega)
            fields = []
            scores = np.zeros((32, 3))
            for L in TASK.design:
                modes = sample_modes(L, params, simulation_rng, k_ref=k_ref, n=32)
                fields.append(
                    torch.from_numpy(field_from_modes(modes, L).astype(np.float32))
                )
                scores += score_modes(modes, L, params, k_ref=k_ref)[:, :3]
            targets = torch.from_numpy((scores @ inverse_sqrt).astype(np.float32))
            point_losses.append(((head(model.encode(tuple(fields))) - targets) ** 2).mean())
        simulation_loss = torch.stack(point_losses).mean()
        basis = model.encoder.weight.T
        q = q_values(basis, ratio_cells32)
        robust_loss = 0.01 * torch.logsumexp(-q / 0.01, dim=0)
        total_loss = simulation_loss + robust_loss
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        simulation_losses.append(float(simulation_loss.item()))
        robust_losses.append(float(robust_loss.item()))

    encoder = model.encoder.weight.detach().numpy().astype(float)
    evaluations = []
    residuals_psd = True
    for coordinate in COORDINATES:
        ratio = ratios[coordinate]
        certificate = analytic_linear_score_certificate(
            encoder,
            base / ratio[:, None],
            feature_covariance=ratio**2,
        )
        residuals_psd &= certificate.minimum_residual_eigenvalue >= -1e-8
        evaluations.append(
            {
                "alpha": coordinate[0],
                "correction": coordinate[1],
                "q_lower": certificate.information_fraction_lower_bound,
            }
        )
    final_worst_q = float(min(item["q_lower"] for item in evaluations))
    result = {
        "experiment": "23_answer_key_guided_simulation",
        "seed": seed,
        "population_pretraining_worst_q": population_worst_q,
        "final_worst_q": final_worst_q,
        "robust_q_degradation": population_worst_q - final_worst_q,
        "mean_last_100_simulation_mse": float(np.mean(simulation_losses[-100:])),
        "mean_last_100_robust_loss": float(np.mean(robust_losses[-100:])),
        "residuals_psd": bool(residuals_psd),
        "evaluations": evaluations,
        "supervision_scope": "analytic robust encoder objective plus simulated score heads",
    }
    path(seed).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"seed={seed}: population={population_worst_q:.6f} "
        f"final={final_worst_q:.6f} mse={result['mean_last_100_simulation_mse']:.6f}",
        flush=True,
    )
    return result


def aggregate() -> dict:
    records = [json.loads(path(seed).read_text()) for seed in SEEDS]
    final = np.asarray([item["final_worst_q"] for item in records])
    gates = {
        "G-23-1": {
            "pass": all(np.isfinite(item["mean_last_100_simulation_mse"]) for item in records),
            "criterion": "five finite two-stage runs",
        },
        "G-23-2": {
            "pass": all(item["final_worst_q"] >= 0.98 for item in records),
            "criterion": "every final 3D encoder has worst q lower >=0.98",
        },
        "G-23-3": {
            "pass": all(item["residuals_psd"] for item in records),
            "criterion": "all exact Fisher residuals are PSD",
        },
        "G-23-4": {
            "pass": all(item["robust_q_degradation"] <= 0.02 for item in records),
            "criterion": "simulation stage degrades worst q by at most 0.02",
        },
        "G-23-5": {
            "pass": all(item["mean_last_100_simulation_mse"] < 0.05 for item in records),
            "criterion": "every mean last-100 simulation score MSE is below 0.05",
        },
        "G-23-6": {
            "pass": float(final.std(ddof=1) / final.mean()) < 0.01,
            "criterion": "final worst-q seed CV is below 1%",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "23_answer_key_guided_simulation_aggregate",
        "records": records,
        "mean_final_worst_q": float(final.mean()),
        "minimum_final_worst_q": float(final.min()),
        "final_worst_q_cv": float(final.std(ddof=1) / final.mean()),
        "gates": gates,
        "pass": passed,
        "disposition": (
            "answer_key_guided_simulation_translation_succeeds"
            if passed
            else "answer_key_to_simulation_translation_requires_iteration"
        ),
        "claim_boundary": "not simulation-only; analytic robust supervision is required",
    }
    (RESULTS / "23_answer_key_guided_simulation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (RESULTS / "23_report.md").write_text(
        "\n".join(
            [
                "# Experiment 23 — answer-key-guided simulation training",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                f"Mean final worst q: `{report['mean_final_worst_q']:.6f}`; "
                f"minimum: `{report['minimum_final_worst_q']:.6f}`; "
                f"CV: `{report['final_worst_q_cv']:.6f}`.",
                "",
                "Claim boundary: analytic robust supervision is part of training; "
                "this is not a simulation-only encoder result.",
                "",
            ]
        )
    )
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
