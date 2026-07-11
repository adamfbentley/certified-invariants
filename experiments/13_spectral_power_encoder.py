"""Experiment 13 — physics-aligned learned spectral-power bottleneck.

The task, point, bottleneck dimension, five seeds, 600 steps, and Tier-1
certificate match Experiment 06. Only the encoder changes: centered Fourier
powers feed a learned rank-three linear bottleneck.

Gates: five finite runs; all certificates PSD/nonleaking with matrix
disagreement <10%; every q >=0.80; mean q exceeds the generic CNN reference.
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
from certinv.training import train_spectral_power_score  # noqa: E402


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
POINT = ParameterPoint(0.5, 0.0, 0.1)
SEEDS = tuple(range(5))
RESULTS = ROOT / "results"
CNN_REFERENCE = 0.05005402939996684


def path(seed: int) -> pathlib.Path:
    return RESULTS / f"13_spectral_power_seed{seed}.json"


def run_seed(seed: int, force: bool = False) -> dict:
    if path(seed).exists() and not force:
        return json.loads(path(seed).read_text())
    import torch

    torch.set_num_threads(1)
    model, trace = train_spectral_power_score(
        TASK, POINT, bottleneck_dim=3, n_steps=600, batch_size=64, seed=seed
    )
    certificate = certify_raw_representation(
        model, TASK, POINT, n=12_000, seed=2_500_000 + seed
    )
    result = {
        "seed": seed,
        "training": {
            "initial_loss": trace.losses[0],
            "final_loss": trace.losses[-1],
            "mean_last_100": float(np.mean(trace.losses[-100:])),
        },
        "certificate": {
            "information_fraction": certificate.information_fraction,
            "minimum_eigenvalue": certificate.minimum_induced_eigenvalue,
            "relative_matrix_disagreement": certificate.relative_matrix_disagreement,
            "data_processing_violation": certificate.data_processing_violation,
        },
    }
    path(seed).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"seed={seed}: loss={result['training']['mean_last_100']:.5f} "
        f"q={certificate.information_fraction}",
        flush=True,
    )
    return result


def aggregate() -> dict:
    records = [json.loads(path(seed).read_text()) for seed in SEEDS]
    finite = all(
        np.isfinite(record["training"]["final_loss"]) for record in records
    )
    valid = all(
        record["certificate"]["information_fraction"] is not None
        and record["certificate"]["minimum_eigenvalue"] > 0.0
        and not record["certificate"]["data_processing_violation"]
        for record in records
    )
    agreement = all(
        record["certificate"]["relative_matrix_disagreement"] < 0.10
        for record in records
    )
    values = [record["certificate"]["information_fraction"] for record in records]
    q = np.asarray([value for value in values if value is not None], dtype=float)
    all_near_ceiling = len(q) == len(SEEDS) and bool(np.all(q >= 0.80))
    gates = {
        "G-13-1": {"pass": bool(finite), "criterion": "five finite runs"},
        "G-13-2": {
            "pass": bool(valid),
            "criterion": "all Tier-1 certificates PSD and nonleaking",
        },
        "G-13-3": {
            "pass": bool(agreement),
            "criterion": "all matrix disagreements below 10%",
        },
        "G-13-4": {
            "pass": all_near_ceiling,
            "criterion": "every seed retains at least 80% of effective information",
        },
        "G-13-5": {
            "pass": bool(q.size == len(SEEDS) and q.mean() > CNN_REFERENCE),
            "criterion": "mean q exceeds generic raw CNN reference",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "13_spectral_power_encoder",
        "information_fraction_mean": float(q.mean()) if q.size else None,
        "information_fraction_sem": (
            float(q.std(ddof=1) / np.sqrt(q.size)) if q.size > 1 else None
        ),
        "information_fraction_minimum": float(q.min()) if q.size else None,
        "generic_raw_cnn_reference": CNN_REFERENCE,
        "gates": gates,
        "pass": passed,
        "architecture_status": "within_20pct_of_ceiling" if all_near_ceiling else "iterate",
    }
    (RESULTS / "13_spectral_power_encoder.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (RESULTS / "13_report.md").write_text(
        "\n".join(
            [
                "# Experiment 13 — spectral-power encoder",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                f"Mean q: `{report['information_fraction_mean']}` ± "
                f"`{report['information_fraction_sem']}`; minimum seed q: "
                f"`{report['information_fraction_minimum']}`.",
                "",
                f"Architecture disposition: **{report['architecture_status']}**.",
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
