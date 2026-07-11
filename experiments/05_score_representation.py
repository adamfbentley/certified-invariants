"""Experiment 05 — score-directed representation learning.

Train a 3D bottleneck to predict the three whitened analytic local scores at
the regular point (alpha=.5,a0=0,b=.1,omega=1). This changes the objective in
response to the retired MSE-trained representation certificate.

G-05-1 five finite seeds; G-05-2 every cross-moment certificate is PSD and
nonleaking; G-05-3 cross/prediction matrices agree within 10%; G-05-4 mean
information fraction exceeds 0.01 (the retired Bayes point estimate was
0.0068 and below bootstrap resolution).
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
from certinv.certification import certify_summary_representation  # noqa: E402
from certinv.training import train_summary_score  # noqa: E402


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
POINT = ParameterPoint(0.5, 0.0, 0.1)
SEEDS = tuple(range(5))
RESULTS = ROOT / "results"


def path(seed):
    return RESULTS / f"05_score_seed{seed}.json"


def run_seed(seed, force=False):
    if path(seed).exists() and not force:
        return json.loads(path(seed).read_text())
    import torch

    torch.set_num_threads(1)
    model, trace = train_summary_score(
        TASK,
        POINT,
        bottleneck_dim=3,
        n_steps=1_500,
        batch_size=256,
        seed=seed,
    )
    cert = certify_summary_representation(
        model, TASK, POINT, n=50_000, seed=1_500_000 + seed
    )
    result = {
        "seed": seed,
        "training": {
            "initial_loss": trace.losses[0],
            "final_loss": trace.losses[-1],
            "mean_last_100": float(np.mean(trace.losses[-100:])),
        },
        "certificate": {
            "full_effective_information": cert.full_effective_information,
            "induced_effective_information": cert.induced_effective_information,
            "information_fraction": cert.information_fraction,
            "prediction_information_fraction": cert.prediction_information_fraction,
            "minimum_eigenvalue": cert.minimum_induced_eigenvalue,
            "relative_matrix_disagreement": cert.relative_matrix_disagreement,
            "data_processing_violation": cert.data_processing_violation,
        },
    }
    path(seed).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"seed={seed}: loss={result['training']['mean_last_100']:.4f} "
        f"q={cert.information_fraction} eig={cert.minimum_induced_eigenvalue:.5f}",
        flush=True,
    )
    return result


def aggregate():
    records = [json.loads(path(seed).read_text()) for seed in SEEDS]
    finite = all(np.isfinite(record["training"]["final_loss"]) for record in records)
    valid = all(
        record["certificate"]["information_fraction"] is not None
        and record["certificate"]["minimum_eigenvalue"] > 0
        and not record["certificate"]["data_processing_violation"]
        for record in records
    )
    agreement = all(
        record["certificate"]["relative_matrix_disagreement"] < 0.10
        for record in records
    )
    fractions = np.asarray(
        [
            record["certificate"]["information_fraction"]
            for record in records
            if record["certificate"]["information_fraction"] is not None
        ]
    )
    mean = float(fractions.mean()) if fractions.size else None
    sem = (
        float(fractions.std(ddof=1) / np.sqrt(fractions.size))
        if fractions.size > 1
        else None
    )
    improvement = mean is not None and mean > 0.01
    gates = {
        "G-05-1": {"pass": bool(finite), "criterion": "five finite completed seeds"},
        "G-05-2": {"pass": bool(valid), "criterion": "all certificates PSD and nonleaking"},
        "G-05-3": {"pass": bool(agreement), "criterion": "all matrix disagreements <10%"},
        "G-05-4": {"pass": bool(improvement), "criterion": "mean information fraction >0.01"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "05_score_representation",
        "seeds": list(SEEDS),
        "valid_certificate_count": int(fractions.size),
        "information_fraction_mean": mean,
        "information_fraction_sem": sem,
        "gates": gates,
        "pass": passed,
    }
    (RESULTS / "05_score_representation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (RESULTS / "05_report.md").write_text(
        "\n".join(
            [
                "# Experiment 05 — score-directed representation",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                f"Mean certified information fraction: `{mean}` ± `{sem}`.",
                "",
            ]
        )
    )
    print(json.dumps(report, indent=2))
    return report


def main():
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
