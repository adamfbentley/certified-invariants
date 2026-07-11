"""Experiment 14 — resolve near-ceiling Tier-1 overshoots from Experiment 13.

Seeds 2 and 4 exceeded q=1 by 0.18% and 0.14% at the single-dataset budget.
The exact-score Experiment-12 control shows that such point overshoots occur at
the known q=1 boundary. This audit replays the identical trained models and uses
eight independent 30,000-sample certificates plus 10,000 replicate bootstraps.

Gates: mean PSD; >=99% valid bootstrap Schur complements; point q within 5% of
one; the bootstrap lower 95% endpoint does not exceed the exact ceiling; and
matrix disagreement <1%. No estimate is clipped.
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
from certinv.information import replicated_cross_moment_summary  # noqa: E402
from certinv.training import train_spectral_power_score  # noqa: E402


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
POINT = ParameterPoint(0.5, 0.0, 0.1)
SEEDS = (2, 4)
RESULTS = ROOT / "results"


def path(seed: int) -> pathlib.Path:
    return RESULTS / f"14_near_ceiling_seed{seed}.json"


def run_seed(seed: int, force: bool = False) -> dict:
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    if path(seed).exists() and not force:
        return json.loads(path(seed).read_text())
    import torch

    torch.set_num_threads(1)
    model, trace = train_spectral_power_score(
        TASK, POINT, bottleneck_dim=3, n_steps=600, batch_size=64, seed=seed
    )
    certificates = []
    for replicate in range(8):
        certificate = certify_raw_representation(
            model,
            TASK,
            POINT,
            n=30_000,
            seed=2_600_000 + 10_000 * SEEDS.index(seed) + replicate,
        )
        certificates.append(certificate)
        print(
            f"seed={seed} replicate={replicate}: q={certificate.information_fraction}",
            flush=True,
        )
    summary = replicated_cross_moment_summary(
        np.asarray([item.induced_cross_moment_fisher for item in certificates]),
        np.asarray([item.induced_prediction_fisher for item in certificates]),
        certificates[0].full_fisher,
        target=0,
        nuisances=(1, 2),
        bootstrap_draws=10_000,
        seed=2_700_000 + seed,
    )
    gates = {
        "mean_positive_definite": bool(np.min(summary.mean_eigenvalues) > 0.0),
        "bootstrap_valid_at_least_99pct": bool(
            summary.bootstrap_valid_fraction >= 0.99
        ),
        "point_q_within_5pct_of_one": bool(
            summary.information_fraction is not None
            and abs(summary.information_fraction - 1.0) <= 0.05
        ),
        "bootstrap_ceiling_compatible": bool(
            summary.bootstrap_ceiling_compatible
        ),
        "matrix_disagreement_below_1pct": bool(
            summary.relative_matrix_disagreement < 0.01
        ),
    }
    passed = all(gates.values())
    result = {
        "experiment": "14_near_ceiling_resolution",
        "seed": seed,
        "trigger_tier1_q": json.loads(
            (RESULTS / f"13_spectral_power_seed{seed}.json").read_text()
        )["certificate"]["information_fraction"],
        "training_mean_last_100_loss": float(np.mean(trace.losses[-100:])),
        "replicates": 8,
        "samples_per_replicate": 30_000,
        "information_fraction": summary.information_fraction,
        "induced_effective_information": summary.induced_effective_information,
        "full_effective_information": summary.full_effective_information,
        "bootstrap_valid_fraction": summary.bootstrap_valid_fraction,
        "bootstrap_lower_95": summary.bootstrap_lower_95,
        "bootstrap_upper_95": summary.bootstrap_upper_95,
        "point_data_processing_violation": summary.data_processing_violation,
        "bootstrap_ceiling_compatible": summary.bootstrap_ceiling_compatible,
        "mean_eigenvalues": summary.mean_eigenvalues.tolist(),
        "relative_matrix_disagreement": summary.relative_matrix_disagreement,
        "gates": gates,
        "pass": passed,
        "disposition": (
            "FINITE_SAMPLE_OVERSHOOT_RESOLVED" if passed else "CEILING_COMPATIBILITY_FAILED"
        ),
    }
    path(seed).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def aggregate() -> dict:
    records = [json.loads(path(seed).read_text()) for seed in SEEDS]
    passed = all(record["pass"] for record in records)
    report = {
        "experiment": "14_near_ceiling_resolution_aggregate",
        "seeds": records,
        "pass": passed,
        "architecture_disposition": (
            "spectral_power_encoder_meets_80pct_gate_under_tiered_certificate"
            if passed
            else "spectral_power_encoder_ceiling_claim_unresolved"
        ),
        "tier1_disposition": "Experiment 13 remains a Tier-1 failure",
    }
    (RESULTS / "14_near_ceiling_resolution.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (RESULTS / "14_report.md").write_text(
        "\n".join(
            [
                "# Experiment 14 — near-ceiling resolution",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                *[
                    f"- Seed {record['seed']}: q={record['information_fraction']}, "
                    f"95% induced-I interval=[{record['bootstrap_lower_95']}, "
                    f"{record['bootstrap_upper_95']}], exact ceiling="
                    f"{record['full_effective_information']}."
                    for record in records
                ],
                "",
                f"Disposition: `{report['architecture_disposition']}`.",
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
