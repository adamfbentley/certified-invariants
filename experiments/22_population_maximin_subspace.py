"""Experiment 22 — numerical population maximin subspace candidates.

Optimize a smooth minimum of the exact analytic q lower bounds over the 5x5
alpha-by-b grid directly on a QR-parameterized subspace. Test dimensions {3,6}
from five fixed perturbations of the pooled-SVD initialization. This diagnoses
the optimization gap in Experiment 19; it is a numerical candidate, not a
global maximin proof.

Fixed settings: 1500 Adam steps, lr=0.02, smooth-min temperature 0.01. Gates:
finite runs and PSD residuals; every 6D run clears q>=0.80; final 6D worst-q CV
<2%; median final worst q improves over initialization for each dimension.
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


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
REFERENCE = ParameterPoint(0.5, 0.0, 0.0)
COORDINATES = tuple(
    (alpha, correction)
    for alpha in (0.35, 0.425, 0.5, 0.575, 0.65)
    for correction in (-0.25, -0.125, 0.0, 0.125, 0.25)
)
DIMENSIONS = (3, 6)
SEEDS = tuple(range(5))
RESULTS = ROOT / "results"


def path(dimension: int, seed: int) -> pathlib.Path:
    return RESULTS / f"22_maximin_dimension{dimension}_seed{seed}.json"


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


def pooled_basis() -> tuple[np.ndarray, np.ndarray, dict]:
    base = spectral_score_weight_matrix(TASK, REFERENCE, whiten=False)
    fisher = TASK.fisher(REFERENCE)
    values, vectors = np.linalg.eigh(fisher)
    inverse_sqrt = vectors @ np.diag(values ** -0.5) @ vectors.T
    ratios = {
        coordinate: variance_ratio(ParameterPoint(coordinate[0], 0.0, coordinate[1]))
        for coordinate in COORDINATES
    }
    pooled = np.column_stack(
        [(base / ratios[coordinate][:, None]) @ inverse_sqrt for coordinate in COORDINATES]
    )
    left = np.linalg.svd(pooled, full_matrices=False)[0]
    return left, base, ratios


def run_cell(dimension: int, seed: int, force: bool = False) -> dict:
    if dimension not in DIMENSIONS or seed not in SEEDS:
        raise ValueError("dimension or seed outside declared grid")
    if path(dimension, seed).exists() and not force:
        return json.loads(path(dimension, seed).read_text())
    import torch

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    left, base, ratios = pooled_basis()
    rng = np.random.default_rng(3_000_000 + 100 * dimension + seed)
    initial = left[:, :dimension] + 0.01 * rng.normal(size=(left.shape[0], dimension))
    raw = torch.nn.Parameter(torch.from_numpy(initial))
    optimizer = torch.optim.Adam([raw], lr=0.02)
    base_t = torch.from_numpy(base)
    cell_data = []
    for coordinate in COORDINATES:
        ratio = ratios[coordinate]
        cell_data.append(
            (
                torch.from_numpy(ratio**2),
                torch.from_numpy(base / ratio[:, None]),
            )
        )
    full_effective = TASK.effective_information(REFERENCE)

    def q_values(basis):
        outputs = []
        for covariance, score in cell_data:
            weighted_basis = covariance[:, None] * basis
            var_z = basis.T @ weighted_basis
            cross = score.T @ weighted_basis
            induced = cross @ torch.linalg.pinv(var_z, hermitian=True) @ cross.T
            nuisance = induced[1:, 1:]
            effective = induced[0, 0] - induced[0, 1:] @ torch.linalg.pinv(
                nuisance, hermitian=True
            ) @ induced[1:, 0]
            outputs.append(effective / full_effective)
        return torch.stack(outputs)

    with torch.no_grad():
        initial_basis = torch.linalg.qr(raw, mode="reduced").Q
        initial_worst = float(torch.min(q_values(initial_basis)).item())
    losses = []
    for _ in range(1_500):
        basis = torch.linalg.qr(raw, mode="reduced").Q
        q = q_values(basis)
        loss = 0.01 * torch.logsumexp(-q / 0.01, dim=0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    with torch.no_grad():
        final_basis = torch.linalg.qr(raw, mode="reduced").Q.numpy()
    evaluations = []
    residuals_psd = True
    for coordinate in COORDINATES:
        ratio = ratios[coordinate]
        certificate = analytic_linear_score_certificate(
            final_basis.T,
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
    final_worst = float(min(item["q_lower"] for item in evaluations))
    result = {
        "experiment": "22_population_maximin_subspace",
        "dimension": dimension,
        "seed": seed,
        "initial_worst_q": initial_worst,
        "final_worst_q": final_worst,
        "improvement": final_worst - initial_worst,
        "final_smooth_loss": losses[-1],
        "residuals_psd": bool(residuals_psd),
        "evaluations": evaluations,
        "maximin_status": "numerical_candidate_not_global_proof",
    }
    path(dimension, seed).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"dimension={dimension} seed={seed}: "
        f"initial={initial_worst:.6f} final={final_worst:.6f}",
        flush=True,
    )
    return result


def aggregate() -> dict:
    summaries = []
    records_by_dimension = {}
    for dimension in DIMENSIONS:
        records = [json.loads(path(dimension, seed).read_text()) for seed in SEEDS]
        records_by_dimension[dimension] = records
        initial = np.asarray([item["initial_worst_q"] for item in records])
        final = np.asarray([item["final_worst_q"] for item in records])
        summaries.append(
            {
                "dimension": dimension,
                "median_initial_worst_q": float(np.median(initial)),
                "median_final_worst_q": float(np.median(final)),
                "minimum_final_worst_q": float(final.min()),
                "maximum_final_worst_q": float(final.max()),
                "final_worst_q_cv": float(final.std(ddof=1) / final.mean()),
                "median_improved": bool(np.median(final) > np.median(initial)),
            }
        )
    six = next(item for item in summaries if item["dimension"] == 6)
    all_records = [item for records in records_by_dimension.values() for item in records]
    gates = {
        "G-22-1": {
            "pass": all(np.isfinite(item["final_worst_q"]) for item in all_records),
            "criterion": "all ten numerical optimizations are finite",
        },
        "G-22-2": {
            "pass": all(item["residuals_psd"] for item in all_records),
            "criterion": "all exact Fisher residual checks are PSD",
        },
        "G-22-3": {
            "pass": all(item["final_worst_q"] >= 0.80 for item in records_by_dimension[6]),
            "criterion": "every 6D numerical candidate clears q>=0.80",
        },
        "G-22-4": {
            "pass": six["final_worst_q_cv"] < 0.02,
            "criterion": "6D final worst-q CV is below 2%",
        },
        "G-22-5": {
            "pass": all(item["median_improved"] for item in summaries),
            "criterion": "median worst q improves over initialization at both dimensions",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    three = next(item for item in summaries if item["dimension"] == 3)
    report = {
        "experiment": "22_population_maximin_subspace_aggregate",
        "dimension_summaries": summaries,
        "gates": gates,
        "pass": passed,
        "three_dimensional_candidate_clears_80pct": three["minimum_final_worst_q"] >= 0.80,
        "interpretation": (
            "simulation_training_gap_confirmed_6d_population_objective_succeeds"
            if passed
            else "population_subspace_optimization_unresolved"
        ),
        "maximin_status": "numerical_candidate_not_global_proof",
    }
    (RESULTS / "22_population_maximin_subspace.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (RESULTS / "22_report.md").write_text(
        "\n".join(
            [
                "# Experiment 22 — population maximin subspace candidates",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                *[
                    f"- {item['dimension']}D: median initial="
                    f"{item['median_initial_worst_q']:.6f}, median final="
                    f"{item['median_final_worst_q']:.6f}, minimum final="
                    f"{item['minimum_final_worst_q']:.6f}."
                    for item in summaries
                ],
                "",
                "These are numerical candidates, not a global maximin proof.",
                "",
            ]
        )
    )
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimension", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        return 0 if aggregate()["pass"] else 1
    if args.dimension is None or args.seed is None:
        parser.error("provide --dimension and --seed, or --aggregate")
    run_cell(args.dimension, args.seed, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
