"""Experiment 01f — simulation validation of surrogate summary pairs.

Run after 01e. Exact log-width samples are drawn at each surrogate
least-favourable pair and summary KL is estimated independently with a kNN
density-ratio estimator.

Preregistered gates:

G-01f-1 exact data processing
    Mean estimated summary KL is no larger than exact raw KL plus 3 SEM.
G-01f-2 neighbour stability
    k=5 and k=10 estimates differ by less than 0.10 in joint KL.
G-01f-3 surrogate agreement
    Estimated joint summary KL differs from the surrogate target 0.5 by less
    than 0.15. Cells failing this gate are not used in a headroom decision.

This remains a simulation estimate, not an analytic summary certificate.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certinv.baselines import DESIGN  # noqa: E402
from certinv.structured import LogCorrectionParameters, kl_divergence_design  # noqa: E402
from certinv.summary_validation import (  # noqa: E402
    knn_kl_divergence,
    sample_logwidth_ladder,
)


RESULTS = ROOT / "results"
SOURCE = RESULTS / "01e_summary_surrogate_headroom.json"
N_REPLICATES = 5
N_SAMPLES = 20_000


def summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values)
    return {
        "mean": float(array.mean()),
        "sem": float(array.std(ddof=1) / np.sqrt(array.size)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def parameters(pair: dict, separation: float):
    amplitude = pair["amplitude_difference"]
    first = LogCorrectionParameters(
        alpha=pair["alpha_first"],
        log_amplitude=0.5 * amplitude,
        correction=pair["correction_first"],
        omega=pair["omega_first"],
    )
    second = LogCorrectionParameters(
        alpha=pair["alpha_first"] + separation,
        log_amplitude=-0.5 * amplitude,
        correction=pair["correction_second"],
        omega=pair["omega_second"],
    )
    return first, second


def main() -> int:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    cells = {}
    all_data_processing = True
    all_neighbour_stability = True
    all_surrogate_agreement = True
    for bound in source["bounds"]:
        for replicates in source["replicate_counts"]:
            entry = source["summary_table"][str(bound)][str(replicates)]
            first, second = parameters(
                entry["least_favourable_pair"], entry["separation"]
            )
            raw_single = kl_divergence_design(DESIGN, first, second)
            k5_values = []
            k10_values = []
            cell_number = int(1_000 * float(bound)) + int(replicates)
            for replicate in range(N_REPLICATES):
                first_samples = sample_logwidth_ladder(
                    first,
                    n=N_SAMPLES,
                    seed=900_000 + cell_number * 100 + replicate * 2,
                )
                second_samples = sample_logwidth_ladder(
                    second,
                    n=N_SAMPLES,
                    seed=900_001 + cell_number * 100 + replicate * 2,
                )
                k5_values.append(
                    knn_kl_divergence(first_samples, second_samples, neighbors=5)
                )
                k10_values.append(
                    knn_kl_divergence(first_samples, second_samples, neighbors=10)
                )
            k5 = summary(k5_values)
            k10 = summary(k10_values)
            joint_k10 = replicates * k10["mean"]
            joint_sem = replicates * k10["sem"]
            data_processing = k10["mean"] <= raw_single + 3.0 * k10["sem"]
            neighbour_stability = (
                replicates * abs(k5["mean"] - k10["mean"]) < 0.10
            )
            surrogate_agreement = abs(joint_k10 - 0.5) < 0.15
            all_data_processing &= data_processing
            all_neighbour_stability &= neighbour_stability
            all_surrogate_agreement &= surrogate_agreement
            key = f"B={bound},m={replicates}"
            cells[key] = {
                "bound": bound,
                "sample_replicates": replicates,
                "separation": entry["separation"],
                "raw_single_kl": raw_single,
                "raw_joint_kl": replicates * raw_single,
                "surrogate_joint_kl": entry["joint_kl"],
                "knn_k5_single_kl": k5,
                "knn_k10_single_kl": k10,
                "knn_k10_joint_kl": joint_k10,
                "knn_k10_joint_sem": joint_sem,
                "data_processing_pass": bool(data_processing),
                "neighbour_stability_pass": bool(neighbour_stability),
                "surrogate_agreement_pass": bool(surrogate_agreement),
                "least_favourable_pair": entry["least_favourable_pair"],
            }
            print(
                f"{key}: surrogate={entry['joint_kl']:.3f} "
                f"kNN={joint_k10:.3f}±{joint_sem:.3f} "
                f"raw={replicates*raw_single:.3f} "
                f"agree={surrogate_agreement}",
                flush=True,
            )

    gates = {
        "G-01f-1": {"pass": bool(all_data_processing), "criterion": "estimated summary KL <= exact raw KL + 3 SEM"},
        "G-01f-2": {"pass": bool(all_neighbour_stability), "criterion": "k=5 vs k=10 joint KL difference < 0.10"},
        "G-01f-3": {"pass": bool(all_surrogate_agreement), "criterion": "|estimated joint KL - 0.5| < 0.15"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    usable = [key for key, cell in cells.items() if cell["surrogate_agreement_pass"]]
    report = {
        "experiment": "01f_summary_pair_validation",
        "configuration": {
            "n_independent_replicates": N_REPLICATES,
            "n_samples_per_distribution_per_replicate": N_SAMPLES,
            "neighbors": [5, 10],
        },
        "cells": cells,
        "gates": gates,
        "pass": passed,
        "usable_cells": usable,
        "exact_certificate": False,
    }
    (RESULTS / "01f_summary_pair_validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Experiment 01f — simulation validation of summary pairs",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| cell | surrogate joint KL | kNN joint KL ± SEM | exact raw joint KL | agreement |",
        "|---|---:|---:|---:|---|",
    ]
    for key, cell in cells.items():
        lines.append(
            f"| {key} | {cell['surrogate_joint_kl']:.3f} | "
            f"{cell['knn_k10_joint_kl']:.3f} ± {cell['knn_k10_joint_sem']:.3f} | "
            f"{cell['raw_joint_kl']:.3f} | "
            f"{'PASS' if cell['surrogate_agreement_pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "Passing cells have agreement between a moment surrogate and an "
            "independent simulation-based estimator. This supports a provisional "
            "map but is not an analytic summary certificate.",
            "",
        ]
    )
    (RESULTS / "01f_report.md").write_text("\n".join(lines), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
