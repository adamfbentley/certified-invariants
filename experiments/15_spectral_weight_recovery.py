"""Experiment 15 — recover the exact whitened score operator.

The spectral-power encoder and linear head are identifiable only through their
composite map, while the encoder row space is identifiable up to an invertible
3D change of coordinates. We therefore compare (i) composite weights with the
exact whitened-score operator and (ii) encoder and answer-key subspaces.

Gates across the same five deterministic seeds: composite relative Frobenius
error <5%; maximum principal angle <5 degrees; minimum target-column cosine
>0.995; composite bias norm <0.05.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.linalg import subspace_angles


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from certinv.benchmark import BenchmarkTask, ParameterPoint  # noqa: E402
from certinv.learning import spectral_score_weight_matrix  # noqa: E402
from certinv.training import train_spectral_power_score  # noqa: E402


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
POINT = ParameterPoint(0.5, 0.0, 0.1)
SEEDS = tuple(range(5))
RESULTS = ROOT / "results"


def main() -> int:
    import torch

    torch.set_num_threads(1)
    answer = spectral_score_weight_matrix(TASK, POINT)
    records = []
    for seed in SEEDS:
        model, trace = train_spectral_power_score(
            TASK, POINT, bottleneck_dim=3, n_steps=600, batch_size=64, seed=seed
        )
        encoder_weight = model.encoder.weight.detach().numpy().astype(float)
        head_weight = model.head.weight.detach().numpy().astype(float)
        composite = encoder_weight.T @ head_weight.T
        composite_bias = (
            model.encoder.bias.detach().numpy().astype(float) @ head_weight.T
            + model.head.bias.detach().numpy().astype(float)
        )
        relative_error = float(np.linalg.norm(composite - answer) / np.linalg.norm(answer))
        angles = np.degrees(subspace_angles(encoder_weight.T, answer))
        cosines = []
        for column in range(answer.shape[1]):
            cosines.append(
                float(
                    composite[:, column] @ answer[:, column]
                    / (
                        np.linalg.norm(composite[:, column])
                        * np.linalg.norm(answer[:, column])
                    )
                )
            )
        record = {
            "seed": seed,
            "mean_last_100_loss": float(np.mean(trace.losses[-100:])),
            "composite_relative_frobenius_error": relative_error,
            "principal_angles_degrees": angles.tolist(),
            "maximum_principal_angle_degrees": float(np.max(angles)),
            "target_column_cosines": cosines,
            "minimum_target_column_cosine": float(np.min(cosines)),
            "composite_bias_norm": float(np.linalg.norm(composite_bias)),
        }
        records.append(record)
        print(
            f"seed={seed}: error={relative_error:.5f} "
            f"angle={record['maximum_principal_angle_degrees']:.4f}deg",
            flush=True,
        )
    gates = {
        "G-15-1": {
            "pass": all(
                record["composite_relative_frobenius_error"] < 0.05
                for record in records
            ),
            "criterion": "every composite operator has <5% relative error",
        },
        "G-15-2": {
            "pass": all(
                record["maximum_principal_angle_degrees"] < 5.0
                for record in records
            ),
            "criterion": "every encoder subspace is within 5 degrees of answer key",
        },
        "G-15-3": {
            "pass": all(
                record["minimum_target_column_cosine"] > 0.995
                for record in records
            ),
            "criterion": "every target-column cosine exceeds 0.995",
        },
        "G-15-4": {
            "pass": all(record["composite_bias_norm"] < 0.05 for record in records),
            "criterion": "every composite bias norm is below 0.05",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "15_spectral_weight_recovery",
        "records": records,
        "mean_composite_relative_error": float(
            np.mean([record["composite_relative_frobenius_error"] for record in records])
        ),
        "maximum_angle_across_seeds_degrees": float(
            max(record["maximum_principal_angle_degrees"] for record in records)
        ),
        "gates": gates,
        "pass": passed,
        "interpretation": (
            "exact_score_operator_rediscovered_up_to_bottleneck_coordinates"
            if passed
            else "near_ceiling_information_did_not_imply_weight_recovery"
        ),
    }
    (RESULTS / "15_spectral_weight_recovery.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (RESULTS / "15_report.md").write_text(
        "\n".join(
            [
                "# Experiment 15 — spectral weight recovery",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                f"Mean composite relative error: `{report['mean_composite_relative_error']:.6f}`.",
                f"Maximum principal angle across seeds: "
                f"`{report['maximum_angle_across_seeds_degrees']:.6f}°`.",
                "",
                f"Interpretation: `{report['interpretation']}`.",
                "",
            ]
        )
    )
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
