"""Experiment 06 — raw-field score-directed bottleneck.

Same local point, score whitening, 3D bottleneck, and certificate as Experiment
05; only the input changes from seven widths to raw fields.

Gates: five finite seeds; every certificate PSD/nonleaking; matrix disagreement
<10%; mean information fraction > the valid Experiment-05 mean 0.01221.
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
from certinv.certification import certify_raw_representation  # noqa: E402
from certinv.training import train_raw_score  # noqa: E402


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
POINT = ParameterPoint(0.5, 0.0, 0.1)
SEEDS = tuple(range(5))
RESULTS = ROOT / "results"


def path(seed):
    return RESULTS / f"06_raw_score_seed{seed}.json"


def run_seed(seed, force=False):
    if path(seed).exists() and not force:
        return json.loads(path(seed).read_text())
    import torch

    torch.set_num_threads(1)
    model, trace = train_raw_score(
        TASK,
        POINT,
        bottleneck_dim=3,
        n_steps=600,
        batch_size=64,
        seed=seed,
    )
    cert = certify_raw_representation(
        model, TASK, POINT, n=12_000, seed=1_600_000 + seed
    )
    result = {
        "seed": seed,
        "training": {
            "initial_loss": trace.losses[0],
            "final_loss": trace.losses[-1],
            "mean_last_100": float(np.mean(trace.losses[-100:])),
        },
        "certificate": {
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
        [record["certificate"]["information_fraction"] for record in records if record["certificate"]["information_fraction"] is not None]
    )
    mean = float(fractions.mean()) if fractions.size else None
    sem = float(fractions.std(ddof=1) / np.sqrt(fractions.size)) if fractions.size > 1 else None
    improvement = mean is not None and mean > 0.012209153739624183
    gates = {
        "G-06-1": {"pass": bool(finite), "criterion": "five finite seeds"},
        "G-06-2": {"pass": bool(valid), "criterion": "all certificates PSD/nonleaking"},
        "G-06-3": {"pass": bool(agreement), "criterion": "all matrix disagreements <10%"},
        "G-06-4": {"pass": bool(improvement), "criterion": "mean q exceeds valid Experiment-05 mean"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "06_raw_score_representation",
        "valid_certificate_count": int(fractions.size),
        "information_fraction_mean": mean,
        "information_fraction_sem": sem,
        "gates": gates,
        "pass": passed,
    }
    (RESULTS / "06_raw_score_representation.json").write_text(json.dumps(report, indent=2) + "\n")
    (RESULTS / "06_report.md").write_text(
        "\n".join(
            [
                "# Experiment 06 — raw score-directed representation",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                f"Mean information fraction: `{mean}` ± `{sem}`.",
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
