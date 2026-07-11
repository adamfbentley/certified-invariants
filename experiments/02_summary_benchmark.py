"""Experiment 02 — first certified Bayes-versus-minimax summary sweep.

Task: fixed omega=1, B=0.25, bottleneck dimension 3.
Five independent seeds are checkpointed separately.

Preregistered gates:

G-02-1 finite completion
    All five seeds complete both regimes with finite losses and risks.
G-02-2 adversary-grid refinement
    Density-5 worst risk is not more than 10% below density-3 worst risk for
    any model (the denser grid contains the coarse grid geometrically; the
    tolerance covers independent Monte Carlo evaluation samples).
G-02-3 representation certificate
    Every local certificate has positive induced matrix, no data-processing
    violation, and <10% cross-moment/prediction-matrix disagreement.
G-02-4 seed stability
    Across-seed coefficient of variation of density-5 worst risk is <25% in
    both regimes.

The minimax-vs-Bayes difference is a result, not an instrument gate.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import pathlib
import sys
import time

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certinv.benchmark import BenchmarkTask, ParameterPoint  # noqa: E402
from certinv.certification import certify_summary_representation  # noqa: E402
from certinv.training import (  # noqa: E402
    evaluate_summary_risk,
    train_summary_bayes,
    train_summary_minimax,
)


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
POINT = ParameterPoint(alpha=0.5, log_amplitude=0.0, correction=0.1)
SEEDS = tuple(range(5))
N_STEPS = 1_200
RESULTS = ROOT / "results"


def checkpoint(seed: int) -> pathlib.Path:
    return RESULTS / f"02_summary_seed{seed}.json"


def certificate_dict(certificate) -> dict:
    return {
        "point": asdict(certificate.point),
        "omega": certificate.omega,
        "full_effective_information": certificate.full_effective_information,
        "induced_effective_information": certificate.induced_effective_information,
        "information_fraction": certificate.information_fraction,
        "prediction_effective_information": certificate.prediction_effective_information,
        "prediction_information_fraction": certificate.prediction_information_fraction,
        "relative_matrix_disagreement": certificate.relative_matrix_disagreement,
        "minimum_induced_eigenvalue": certificate.minimum_induced_eigenvalue,
        "data_processing_violation": certificate.data_processing_violation,
    }


def run_seed(seed: int, *, force: bool = False) -> dict:
    path = checkpoint(seed)
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    started = time.time()
    regimes = {}
    bayes_model, bayes_trace = train_summary_bayes(
        TASK,
        bottleneck_dim=3,
        n_steps=N_STEPS,
        batch_size=256,
        seed=seed,
    )
    minimax_model, minimax_trace = train_summary_minimax(
        TASK,
        bottleneck_dim=3,
        n_steps=N_STEPS,
        samples_per_cell=8,
        adversary_density=3,
        seed=seed,
    )
    for offset, (name, model, trace) in enumerate(
        (("bayes", bayes_model, bayes_trace), ("minimax", minimax_model, minimax_trace))
    ):
        coarse = evaluate_summary_risk(
            model,
            TASK,
            grid_density=3,
            n_per_cell=300,
            seed=700_000 + seed * 10 + offset,
        )
        fine = evaluate_summary_risk(
            model,
            TASK,
            grid_density=5,
            n_per_cell=300,
            seed=710_000 + seed * 10 + offset,
        )
        certificate = certify_summary_representation(
            model,
            TASK,
            POINT,
            n=30_000,
            seed=720_000 + seed * 10 + offset,
        )
        regimes[name] = {
            "trace": {
                "initial_loss": trace.losses[0],
                "final_loss": trace.losses[-1],
                "mean_last_100": float(np.mean(trace.losses[-100:])),
                "worst_cell_last": trace.worst_cells[-1],
            },
            "risk_grid_3": {
                "mean": coarse.mean_risk,
                "worst": coarse.worst_risk,
                "worst_point": asdict(coarse.worst_point),
            },
            "risk_grid_5": {
                "mean": fine.mean_risk,
                "worst": fine.worst_risk,
                "worst_point": asdict(fine.worst_point),
            },
            "certificate": certificate_dict(certificate),
        }
        print(
            f"seed={seed} {name}: worst5={fine.worst_risk:.6f} "
            f"q={certificate.information_fraction} "
            f"matrix_diff={certificate.relative_matrix_disagreement:.4f}",
            flush=True,
        )
    result = {
        "experiment": "02_summary_benchmark",
        "seed": seed,
        "task": TASK.metadata(),
        "configuration": {
            "bottleneck_dim": 3,
            "n_steps": N_STEPS,
            "bayes_batch_size": 256,
            "minimax_adversary_density": 3,
            "minimax_samples_per_cell": 8,
            "evaluation_samples_per_cell": 300,
            "certificate_samples": 30_000,
        },
        "regimes": regimes,
        "seconds": time.time() - started,
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return result


def aggregate() -> dict:
    missing = [seed for seed in SEEDS if not checkpoint(seed).exists()]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")
    records = [json.loads(checkpoint(seed).read_text()) for seed in SEEDS]
    finite = True
    refinement = True
    certificates = True
    summaries = {}
    for regime in ("bayes", "minimax"):
        worst = np.asarray(
            [record["regimes"][regime]["risk_grid_5"]["worst"] for record in records]
        )
        mean = np.asarray(
            [record["regimes"][regime]["risk_grid_5"]["mean"] for record in records]
        )
        fraction_values = [
            record["regimes"][regime]["certificate"]["information_fraction"]
            for record in records
        ]
        valid_fractions = np.asarray(
            [value for value in fraction_values if value is not None], dtype=float
        )
        finite &= bool(np.all(np.isfinite(worst)))
        for record in records:
            coarse = record["regimes"][regime]["risk_grid_3"]["worst"]
            fine = record["regimes"][regime]["risk_grid_5"]["worst"]
            refinement &= fine >= 0.9 * coarse
            cert = record["regimes"][regime]["certificate"]
            certificates &= (
                cert["information_fraction"] is not None
                and
                cert["minimum_induced_eigenvalue"] > 0.0
                and not cert["data_processing_violation"]
                and cert["relative_matrix_disagreement"] < 0.10
            )
        summaries[regime] = {
            "worst_risk_mean": float(worst.mean()),
            "worst_risk_sem": float(worst.std(ddof=1) / np.sqrt(len(worst))),
            "worst_risk_cv": float(worst.std(ddof=1) / worst.mean()),
            "grid_mean_risk_mean": float(mean.mean()),
            "valid_certificate_count": int(valid_fractions.size),
            "information_fraction_mean": (
                None if not valid_fractions.size else float(valid_fractions.mean())
            ),
            "information_fraction_sem": (
                None
                if valid_fractions.size < 2
                else float(valid_fractions.std(ddof=1) / np.sqrt(valid_fractions.size))
            ),
        }
    seed_stability = all(summary["worst_risk_cv"] < 0.25 for summary in summaries.values())
    gates = {
        "G-02-1": {"pass": bool(finite), "criterion": "five finite completed seeds"},
        "G-02-2": {"pass": bool(refinement), "criterion": "fine-grid worst risk >= 0.9 coarse-grid worst"},
        "G-02-3": {"pass": bool(certificates), "criterion": "positive, nonleaking, <10% matrix-disagreement certificates"},
        "G-02-4": {"pass": bool(seed_stability), "criterion": "worst-risk CV <25% in both regimes"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    comparison = {
        "minimax_minus_bayes_worst_risk": summaries["minimax"]["worst_risk_mean"] - summaries["bayes"]["worst_risk_mean"],
        "minimax_over_bayes_worst_risk": summaries["minimax"]["worst_risk_mean"] / summaries["bayes"]["worst_risk_mean"],
    }
    report = {
        "experiment": "02_summary_benchmark",
        "task": TASK.metadata(),
        "seeds": list(SEEDS),
        "summaries": summaries,
        "comparison": comparison,
        "gates": gates,
        "pass": passed,
    }
    (RESULTS / "02_summary_benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Experiment 02 — certified summary benchmark",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| regime | worst MSE mean ± SEM | grid-mean MSE | information fraction mean ± SEM |",
        "|---|---:|---:|---:|",
    ]
    for regime in ("bayes", "minimax"):
        item = summaries[regime]
        lines.append(
            f"| {regime} | {item['worst_risk_mean']:.6f} ± {item['worst_risk_sem']:.6f} | "
            f"{item['grid_mean_risk_mean']:.6f} | "
            f"{item['information_fraction_mean']} ± {item['information_fraction_sem']} |"
        )
    lines.extend(
        [
            "",
            f"Minimax/Bayes worst-risk ratio: `{comparison['minimax_over_bayes_worst_risk']:.3f}`.",
            "",
            "Worst-cell risk and local representation information are separate ledgers.",
            "",
        ]
    )
    (RESULTS / "02_report.md").write_text("\n".join(lines), encoding="utf-8")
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
    run_seed(args.seed, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
