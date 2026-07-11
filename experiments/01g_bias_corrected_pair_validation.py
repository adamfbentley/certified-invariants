"""Experiment 01g — null-bias-corrected summary KL validation.

Trigger: 01f failed neighbour-stability and surrogate-agreement gates because
the seven-dimensional kNN KL estimator has positive finite-sample bias that is
multiplied by the replicate count m.

Preregistered correction: for every cell, replicate, and neighbour count,
estimate KL(P||Q) and KL(P||P') with an independent P' sample of equal size;
use their difference. No clipping is allowed.

G-01g-1 exact data processing
    Bias-corrected mean summary KL <= exact raw KL + 3 SEM.
G-01g-2 neighbour stability
    Corrected k=5 and k=10 joint estimates differ by <0.10.
G-01g-3 surrogate agreement
    Corrected k=10 joint KL differs from 0.5 by <0.15 in every cell.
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
from certinv.summary_validation import knn_kl_divergence, sample_logwidth_ladder  # noqa: E402


RESULTS = ROOT / "results"
SOURCE = RESULTS / "01e_summary_surrogate_headroom.json"
N_REPLICATES = 5
N_SAMPLES = 20_000


def summarize(values):
    array = np.asarray(values)
    return {
        "mean": float(array.mean()),
        "sem": float(array.std(ddof=1) / np.sqrt(array.size)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def make_parameters(pair, separation):
    amplitude = pair["amplitude_difference"]
    return (
        LogCorrectionParameters(
            pair["alpha_first"],
            0.5 * amplitude,
            pair["correction_first"],
            pair["omega_first"],
        ),
        LogCorrectionParameters(
            pair["alpha_first"] + separation,
            -0.5 * amplitude,
            pair["correction_second"],
            pair["omega_second"],
        ),
    )


def main() -> int:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    cells = {}
    gate1 = gate2 = gate3 = True
    for bound in source["bounds"]:
        for m in source["replicate_counts"]:
            entry = source["summary_table"][str(bound)][str(m)]
            first, second = make_parameters(
                entry["least_favourable_pair"], entry["separation"]
            )
            raw_single = kl_divergence_design(DESIGN, first, second)
            corrected = {5: [], 10: []}
            observed = {5: [], 10: []}
            null = {5: [], 10: []}
            cell_number = int(1_000 * float(bound)) + int(m)
            for replicate in range(N_REPLICATES):
                seed = 1_100_000 + cell_number * 100 + replicate * 3
                p = sample_logwidth_ladder(first, n=N_SAMPLES, seed=seed)
                q = sample_logwidth_ladder(second, n=N_SAMPLES, seed=seed + 1)
                p_null = sample_logwidth_ladder(first, n=N_SAMPLES, seed=seed + 2)
                for neighbors in (5, 10):
                    observed_value = knn_kl_divergence(p, q, neighbors=neighbors)
                    null_value = knn_kl_divergence(p, p_null, neighbors=neighbors)
                    observed[neighbors].append(observed_value)
                    null[neighbors].append(null_value)
                    corrected[neighbors].append(observed_value - null_value)
            corrected_summary = {str(k): summarize(v) for k, v in corrected.items()}
            observed_summary = {str(k): summarize(v) for k, v in observed.items()}
            null_summary = {str(k): summarize(v) for k, v in null.items()}
            joint = m * corrected_summary["10"]["mean"]
            joint_sem = m * corrected_summary["10"]["sem"]
            data_processing = corrected_summary["10"]["mean"] <= raw_single + 3 * corrected_summary["10"]["sem"]
            neighbour_stability = m * abs(
                corrected_summary["5"]["mean"] - corrected_summary["10"]["mean"]
            ) < 0.10
            agreement = abs(joint - 0.5) < 0.15
            gate1 &= data_processing
            gate2 &= neighbour_stability
            gate3 &= agreement
            key = f"B={bound},m={m}"
            cells[key] = {
                "bound": bound,
                "sample_replicates": m,
                "separation": entry["separation"],
                "surrogate_joint_kl": entry["joint_kl"],
                "raw_single_kl": raw_single,
                "raw_joint_kl": m * raw_single,
                "observed_knn": observed_summary,
                "null_knn": null_summary,
                "bias_corrected_knn": corrected_summary,
                "corrected_k10_joint_kl": joint,
                "corrected_k10_joint_sem": joint_sem,
                "data_processing_pass": bool(data_processing),
                "neighbour_stability_pass": bool(neighbour_stability),
                "surrogate_agreement_pass": bool(agreement),
            }
            print(
                f"{key}: observed={m*observed_summary['10']['mean']:.3f} "
                f"null={m*null_summary['10']['mean']:.3f} "
                f"corrected={joint:.3f}±{joint_sem:.3f} "
                f"agree={agreement}",
                flush=True,
            )

    gates = {
        "G-01g-1": {"pass": bool(gate1), "criterion": "corrected summary KL <= exact raw KL + 3 SEM"},
        "G-01g-2": {"pass": bool(gate2), "criterion": "corrected k=5 vs k=10 joint difference < 0.10"},
        "G-01g-3": {"pass": bool(gate3), "criterion": "|corrected joint KL-0.5| < 0.15"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "01g_bias_corrected_pair_validation",
        "trigger": "01f finite-sample null bias",
        "configuration": {
            "n_replicates": N_REPLICATES,
            "n_samples_per_distribution": N_SAMPLES,
            "null_correction": "KL(P||Q)-KL(P||P') with independent equal-size P'",
        },
        "cells": cells,
        "gates": gates,
        "pass": passed,
    }
    (RESULTS / "01g_bias_corrected_pair_validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Experiment 01g — bias-corrected pair validation",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| cell | surrogate joint KL | corrected kNN joint KL ± SEM | agreement |",
        "|---|---:|---:|---|",
    ]
    for key, cell in cells.items():
        lines.append(
            f"| {key} | {cell['surrogate_joint_kl']:.3f} | "
            f"{cell['corrected_k10_joint_kl']:.3f} ± "
            f"{cell['corrected_k10_joint_sem']:.3f} | "
            f"{'PASS' if cell['surrogate_agreement_pass'] else 'FAIL'} |"
        )
    lines.extend(["", "No corrected estimate was clipped at zero.", ""])
    (RESULTS / "01g_report.md").write_text("\n".join(lines), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
