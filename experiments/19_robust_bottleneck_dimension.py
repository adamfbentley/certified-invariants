"""Experiment 19 — preregistered robust bottleneck dimension test.

Experiment 18 failed with a 3D bottleneck. Test dimensions {6,9}, fixed before
execution, using the identical five training anchors, 600 steps, five seeds,
and 5x5 analytic evaluation grid. The smallest dimension that certifies every
cell is selected; no additional dimension is tried in this experiment.

Gates: all runs finite and Fisher residuals PSD; at least one declared
dimension has q lower >=0.80 on all 125 evaluations and on every held-out cell;
the selected dimension's worst-q seed CV is <5%.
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
    (0.35, -0.25), (0.35, 0.25), (0.5, 0.0),
    (0.65, -0.25), (0.65, 0.25),
)
ALPHAS = (0.35, 0.425, 0.5, 0.575, 0.65)
CORRECTIONS = (-0.25, -0.125, 0.0, 0.125, 0.25)
DIMENSIONS = (6, 9)
SEEDS = tuple(range(5))
RESULTS = ROOT / "results"


def path(dimension: int, seed: int) -> pathlib.Path:
    return RESULTS / f"19_dimension{dimension}_seed{seed}.json"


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


def run_cell(dimension: int, seed: int, force: bool = False) -> dict:
    if dimension not in DIMENSIONS or seed not in SEEDS:
        raise ValueError("dimension or seed is outside the declared grid")
    if path(dimension, seed).exists() and not force:
        return json.loads(path(dimension, seed).read_text())
    import torch

    torch.set_num_threads(1)
    points = tuple(
        ParameterPoint(alpha, 0.0, correction)
        for alpha, correction in TRAINING_COORDINATES
    )
    model, trace = train_shared_spectral_power_score(
        TASK,
        REFERENCE,
        points,
        bottleneck_dim=dimension,
        n_steps=600,
        batch_size_per_point=32,
        seed=seed,
    )
    encoder = model.encoder.weight.detach().numpy().astype(float)
    base_score_weight = spectral_score_weight_matrix(TASK, REFERENCE, whiten=False)
    evaluations = []
    for alpha in ALPHAS:
        for correction in CORRECTIONS:
            coordinate = (alpha, correction)
            ratio = variance_ratio(ParameterPoint(alpha, 0.0, correction))
            certificate = analytic_linear_score_certificate(
                encoder,
                base_score_weight / ratio[:, None],
                feature_covariance=ratio**2,
            )
            evaluations.append(
                {
                    "alpha": alpha,
                    "correction": correction,
                    "held_out": coordinate not in TRAINING_COORDINATES,
                    "q_lower": certificate.information_fraction_lower_bound,
                    "minimum_residual_eigenvalue": certificate.minimum_residual_eigenvalue,
                }
            )
    result = {
        "experiment": "19_robust_bottleneck_dimension",
        "dimension": dimension,
        "seed": seed,
        "mean_last_100_loss": float(np.mean(trace.losses[-100:])),
        "evaluations": evaluations,
        "worst_q_lower": float(min(item["q_lower"] for item in evaluations)),
        "worst_held_out_q_lower": float(
            min(item["q_lower"] for item in evaluations if item["held_out"])
        ),
    }
    path(dimension, seed).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"dimension={dimension} seed={seed}: "
        f"loss={result['mean_last_100_loss']:.5f} "
        f"worst_q={result['worst_q_lower']:.6f}",
        flush=True,
    )
    return result


def aggregate() -> dict:
    summaries = []
    all_records = []
    for dimension in DIMENSIONS:
        records = [json.loads(path(dimension, seed).read_text()) for seed in SEEDS]
        all_records.extend(records)
        evaluations = [item for record in records for item in record["evaluations"]]
        worst = np.asarray([record["worst_q_lower"] for record in records])
        summary = {
            "dimension": dimension,
            "finite": all(np.isfinite(record["mean_last_100_loss"]) for record in records),
            "residuals_psd": all(
                item["minimum_residual_eigenvalue"] >= -1e-8 for item in evaluations
            ),
            "all_q_at_least_80pct": all(item["q_lower"] >= 0.80 for item in evaluations),
            "held_out_q_at_least_80pct": all(
                item["q_lower"] >= 0.80 for item in evaluations if item["held_out"]
            ),
            "minimum_q_lower_across_125": float(
                min(item["q_lower"] for item in evaluations)
            ),
            "worst_q_seed_cv": float(worst.std(ddof=1) / worst.mean()),
        }
        summary["pass"] = bool(
            summary["finite"]
            and summary["residuals_psd"]
            and summary["all_q_at_least_80pct"]
            and summary["held_out_q_at_least_80pct"]
            and summary["worst_q_seed_cv"] < 0.05
        )
        summaries.append(summary)
    passing = [item["dimension"] for item in summaries if item["pass"]]
    selected = min(passing) if passing else None
    gates = {
        "G-19-1": {
            "pass": all(item["finite"] for item in summaries),
            "criterion": "all ten declared runs are finite",
        },
        "G-19-2": {
            "pass": all(item["residuals_psd"] for item in summaries),
            "criterion": "all analytic Fisher residuals are PSD",
        },
        "G-19-3": {
            "pass": selected is not None,
            "criterion": "at least one declared dimension certifies every grid cell",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "19_robust_bottleneck_dimension_aggregate",
        "dimension_summaries": summaries,
        "selected_minimum_dimension": selected,
        "gates": gates,
        "pass": passed,
        "disposition": (
            f"smallest_pregistered_passing_dimension_{selected}"
            if selected is not None
            else "dimensions_6_and_9_both_fail_robust_gate"
        ),
    }
    (RESULTS / "19_robust_bottleneck_dimension.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# Experiment 19 — robust bottleneck dimension",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| dimension | minimum q lower | worst-q seed CV | status |",
        "|---:|---:|---:|:---:|",
    ]
    for item in summaries:
        lines.append(
            f"| {item['dimension']} | {item['minimum_q_lower_across_125']:.6f} | "
            f"{item['worst_q_seed_cv']:.6f} | {'PASS' if item['pass'] else 'FAIL'} |"
        )
    lines.extend(["", f"Disposition: `{report['disposition']}`.", ""])
    (RESULTS / "19_report.md").write_text("\n".join(lines))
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
