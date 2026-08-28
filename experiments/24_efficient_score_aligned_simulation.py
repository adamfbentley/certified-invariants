"""Experiment 24 — align simulation training with the efficient-score claim.

Experiment 23 preserved the robust information certificate but failed its
three-component whitened-score MSE gate.  That loss asks a 3D shared subspace
to reconstruct target and nuisance scores, whereas q certifies the
nuisance-adjusted alpha direction.  This preregistered successor keeps the
same population initialization, grid, five training points, and simulation
budget, but trains scalar heads on the normalized full-data efficient score.

Before and after training, exact linear-regression oracle residuals are
reported for both the old three-score target and the aligned efficient-score
target.  This is explicitly analytic-supervision-guided, not simulation-only.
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
from certinv.information import efficient_score_coefficients  # noqa: E402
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
    return RESULTS / f"24_efficient_score_aligned_seed{seed}.json"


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


def oracle_residuals(
    basis: np.ndarray,
    ratio: np.ndarray,
    base_score: np.ndarray,
    inverse_sqrt: np.ndarray,
    efficient_coefficients: np.ndarray,
    effective_information: float,
) -> tuple[float, float]:
    """Return population MSE floors for full-whitened and efficient targets."""

    covariance = ratio**2
    var_z = basis.T @ (covariance[:, None] * basis)
    inverse_var_z = np.linalg.pinv(var_z, hermitian=True)

    full_weight = (base_score / ratio[:, None]) @ inverse_sqrt
    full_covariance = full_weight.T @ (covariance[:, None] * full_weight)
    full_cross = full_weight.T @ (covariance[:, None] * basis)
    full_residual = full_covariance - full_cross @ inverse_var_z @ full_cross.T
    full_mse = float(np.trace(full_residual) / full_residual.shape[0])

    efficient_weight = (
        (base_score / ratio[:, None])
        @ efficient_coefficients
        / np.sqrt(effective_information)
    )
    efficient_variance = float(np.sum(covariance * efficient_weight**2))
    efficient_cross = efficient_weight @ (covariance[:, None] * basis)
    efficient_residual = float(
        efficient_variance - efficient_cross @ inverse_var_z @ efficient_cross.T
    )
    return max(0.0, full_mse), max(0.0, efficient_residual)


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
    efficient_coefficients = efficient_score_coefficients(
        fisher, target=0, nuisances=(1, 2)
    )
    full_effective = TASK.effective_information(REFERENCE)
    ratios = {
        coordinate: variance_ratio(ParameterPoint(coordinate[0], 0.0, coordinate[1]))
        for coordinate in COORDINATES
    }
    pooled = np.column_stack(
        [(base / ratios[c][:, None]) @ inverse_sqrt for c in COORDINATES]
    )
    left = np.linalg.svd(pooled, full_matrices=False)[0]

    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(3_300_000 + seed)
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

    population_oracles = {
        f"{alpha}:{correction}": oracle_residuals(
            population_basis_numpy,
            ratios[(alpha, correction)],
            base,
            inverse_sqrt,
            efficient_coefficients,
            full_effective,
        )
        for alpha, correction in TRAINING_COORDINATES
    }

    torch.set_default_dtype(torch.float32)
    model = build_spectral_power_system(
        TASK, REFERENCE, bottleneck_dim=3, output_dim=1, seed=seed
    )
    with torch.no_grad():
        model.encoder.weight.copy_(
            torch.from_numpy(population_basis_numpy.T.astype(np.float32))
        )
        model.encoder.bias.zero_()
    model.heads = nn.ModuleList([nn.Linear(3, 1) for _ in TRAINING_COORDINATES])
    optimizer = torch.optim.Adam(
        [
            {"params": model.encoder.parameters(), "lr": 1e-4},
            {"params": model.heads.parameters(), "lr": 1e-3},
        ]
    )
    ratio_cells32 = [
        (
            torch.from_numpy((ratios[c] ** 2).astype(np.float32)),
            torch.from_numpy((base / ratios[c][:, None]).astype(np.float32)),
        )
        for c in COORDINATES
    ]
    simulation_rng = np.random.default_rng(seed + 3_400_000)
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
            targets = torch.from_numpy(
                ((scores @ efficient_coefficients) / np.sqrt(full_effective))
                .astype(np.float32)[:, None]
            )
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
    final_basis = encoder.T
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
    final_oracles = {
        f"{alpha}:{correction}": oracle_residuals(
            final_basis,
            ratios[(alpha, correction)],
            base,
            inverse_sqrt,
            efficient_coefficients,
            full_effective,
        )
        for alpha, correction in TRAINING_COORDINATES
    }
    final_worst_q = float(min(item["q_lower"] for item in evaluations))
    result = {
        "experiment": "24_efficient_score_aligned_simulation",
        "seed": seed,
        "population_pretraining_worst_q": population_worst_q,
        "final_worst_q": final_worst_q,
        "robust_q_degradation": population_worst_q - final_worst_q,
        "mean_last_100_efficient_score_mse": float(np.mean(simulation_losses[-100:])),
        "mean_last_100_robust_loss": float(np.mean(robust_losses[-100:])),
        "max_population_full_score_oracle_mse": float(
            max(value[0] for value in population_oracles.values())
        ),
        "max_population_efficient_score_oracle_mse": float(
            max(value[1] for value in population_oracles.values())
        ),
        "mean_final_efficient_score_oracle_mse": float(
            np.mean([value[1] for value in final_oracles.values()])
        ),
        "population_oracle_mse_by_training_point": {
            key: {"full_whitened_score": value[0], "efficient_score": value[1]}
            for key, value in population_oracles.items()
        },
        "final_oracle_mse_by_training_point": {
            key: {"full_whitened_score": value[0], "efficient_score": value[1]}
            for key, value in final_oracles.items()
        },
        "residuals_psd": bool(residuals_psd),
        "evaluations": evaluations,
        "supervision_scope": "analytic robust encoder objective plus simulated efficient scores",
    }
    path(seed).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"seed={seed}: population={population_worst_q:.6f} "
        f"final={final_worst_q:.6f} "
        f"efficient_mse={result['mean_last_100_efficient_score_mse']:.6f} "
        f"oracle={result['mean_final_efficient_score_oracle_mse']:.6f}",
        flush=True,
    )
    return result


def aggregate() -> dict:
    records = [json.loads(path(seed).read_text()) for seed in SEEDS]
    final = np.asarray([item["final_worst_q"] for item in records])
    gates = {
        "G-24-1": {
            "pass": all(np.isfinite(item["mean_last_100_efficient_score_mse"]) for item in records),
            "criterion": "five finite aligned two-stage runs",
        },
        "G-24-2": {
            "pass": all(item["max_population_efficient_score_oracle_mse"] < 0.05 for item in records),
            "criterion": "population 3D answer keys have efficient-score oracle MSE below 0.05",
        },
        "G-24-3": {
            "pass": all(item["final_worst_q"] >= 0.98 for item in records),
            "criterion": "every final 3D encoder has worst q lower >=0.98",
        },
        "G-24-4": {
            "pass": all(item["residuals_psd"] for item in records),
            "criterion": "all exact Fisher residuals are PSD",
        },
        "G-24-5": {
            "pass": all(item["robust_q_degradation"] <= 0.02 for item in records),
            "criterion": "simulation stage degrades worst q by at most 0.02",
        },
        "G-24-6": {
            "pass": all(item["mean_last_100_efficient_score_mse"] < 0.05 for item in records),
            "criterion": "every mean last-100 normalized efficient-score MSE is below 0.05",
        },
        "G-24-7": {
            "pass": all(
                item["mean_last_100_efficient_score_mse"]
                - item["mean_final_efficient_score_oracle_mse"] < 0.03
                for item in records
            ),
            "criterion": "observed MSE is within 0.03 of the final population oracle floor",
        },
        "G-24-8": {
            "pass": float(final.std(ddof=1) / final.mean()) < 0.01,
            "criterion": "final worst-q seed CV is below 1%",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "24_efficient_score_aligned_simulation_aggregate",
        "records": records,
        "mean_final_worst_q": float(final.mean()),
        "minimum_final_worst_q": float(final.min()),
        "final_worst_q_cv": float(final.std(ddof=1) / final.mean()),
        "gates": gates,
        "pass": passed,
        "disposition": (
            "efficient_score_alignment_closes_translation_gap"
            if passed
            else "efficient_score_aligned_translation_requires_iteration"
        ),
        "claim_boundary": "not simulation-only; analytic robust supervision is required",
    }
    (RESULTS / "24_efficient_score_aligned_simulation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# Experiment 24 — efficient-score-aligned simulation training",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        f"Mean final worst q: `{report['mean_final_worst_q']:.6f}`; "
        f"minimum: `{report['minimum_final_worst_q']:.6f}`; "
        f"CV: `{report['final_worst_q_cv']:.6f}`.",
        "",
        "The simulation loss targets the normalized nuisance-adjusted alpha "
        "score. Analytic robust supervision remains part of encoder training.",
        "",
    ]
    (RESULTS / "24_report.md").write_text("\n".join(lines))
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
