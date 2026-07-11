"""Experiment 01h — high-sample audit of the eight pivot-side cells.

The surrogate headroom ratio was below 2x in eight of fifteen cells, making
them the median-determining set. Experiment 01g estimated KL above 0.5 at the
surrogate separations but failed its all-cell agreement gate.

Preregistered final simulation criteria:

G-01h-1 threshold rejection
    In every one of the eight cells, mean joint KL minus 3 SEM is >0.5 at
    n=60,000 exact summaries per distribution and three independent repeats.
    This establishes that each surrogate separation is too large at the
    simulation estimator's resolution.
G-01h-2 neighbour stability
    k=10 and k=20 joint KL estimates differ by <0.10 in every cell.

Passing supports the benchmark-track pivot as strong simulation evidence. It
does not convert the kNN estimate into an analytic certificate.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certinv.structured import LogCorrectionParameters  # noqa: E402
from certinv.summary_validation import knn_kl_divergence, sample_logwidth_ladder  # noqa: E402


RESULTS = ROOT / "results"
SOURCE = RESULTS / "01e_summary_surrogate_headroom.json"
SELECTED = (
    (0.1, 24),
    (0.25, 6),
    (0.25, 24),
    (0.5, 1),
    (0.5, 6),
    (0.5, 24),
    (1.0, 1),
    (1.0, 6),
)
N_SAMPLES = 60_000
N_REPLICATES = 3


def make_parameters(pair, separation):
    amplitude = pair["amplitude_difference"]
    return (
        LogCorrectionParameters(
            pair["alpha_first"], 0.5 * amplitude,
            pair["correction_first"], pair["omega_first"],
        ),
        LogCorrectionParameters(
            pair["alpha_first"] + separation, -0.5 * amplitude,
            pair["correction_second"], pair["omega_second"],
        ),
    )


def summarize(values):
    array = np.asarray(values)
    return float(array.mean()), float(array.std(ddof=1) / np.sqrt(array.size))


def main() -> int:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    cells = {}
    threshold_pass = True
    stability_pass = True
    for bound, m in SELECTED:
        entry = source["summary_table"][str(bound)][str(m)]
        first, second = make_parameters(
            entry["least_favourable_pair"], entry["separation"]
        )
        estimates = {10: [], 20: []}
        cell_number = int(1000 * bound) + m
        for replicate in range(N_REPLICATES):
            seed = 1_300_000 + cell_number * 100 + replicate * 2
            p = sample_logwidth_ladder(first, n=N_SAMPLES, seed=seed)
            q = sample_logwidth_ladder(second, n=N_SAMPLES, seed=seed + 1)
            for neighbors in estimates:
                estimates[neighbors].append(
                    knn_kl_divergence(p, q, neighbors=neighbors)
                )
        mean10, sem10 = summarize(estimates[10])
        mean20, sem20 = summarize(estimates[20])
        joint20, joint_sem20 = m * mean20, m * sem20
        rejects_threshold = joint20 - 3.0 * joint_sem20 > 0.5
        stable = m * abs(mean10 - mean20) < 0.10
        threshold_pass &= rejects_threshold
        stability_pass &= stable
        key = f"B={bound},m={m}"
        cells[key] = {
            "bound": bound,
            "sample_replicates": m,
            "surrogate_headroom": (
                entry["separation"]
                / json.loads((RESULTS / "01a_raw_minimax.json").read_text())["table"][str(bound)][str(m)]["separation"]
            ),
            "surrogate_joint_kl": entry["joint_kl"],
            "k10_single_values": estimates[10],
            "k20_single_values": estimates[20],
            "k10_joint_mean": m * mean10,
            "k20_joint_mean": joint20,
            "k20_joint_sem": joint_sem20,
            "lower_3sem": joint20 - 3.0 * joint_sem20,
            "threshold_rejection_pass": bool(rejects_threshold),
            "neighbour_stability_pass": bool(stable),
        }
        print(
            f"{key}: k20={joint20:.3f}±{joint_sem20:.3f} "
            f"lower3={joint20-3*joint_sem20:.3f} stable={stable}",
            flush=True,
        )
    gates = {
        "G-01h-1": {"pass": bool(threshold_pass), "criterion": "all eight lower-3SEM joint KL > 0.5"},
        "G-01h-2": {"pass": bool(stability_pass), "criterion": "all eight k10/k20 joint differences < 0.10"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "01h_pivot_cell_high_sample",
        "configuration": {
            "selected_cells": [list(cell) for cell in SELECTED],
            "n_samples_per_distribution": N_SAMPLES,
            "n_independent_replicates": N_REPLICATES,
            "neighbors": [10, 20],
        },
        "cells": cells,
        "gates": gates,
        "pass": passed,
        "disposition": (
            "PIVOT_TO_CERTIFIED_BENCHMARK_TRACK"
            if passed
            else "GLOBAL_HEADROOM_UNRESOLVED"
        ),
        "evidence_grade": "simulation-validated, not analytic summary KL",
    }
    (RESULTS / "01h_pivot_cell_high_sample.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Experiment 01h — high-sample pivot audit",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        f"Disposition: **{report['disposition']}**",
        "",
        "| cell | surrogate headroom | k20 joint KL ± SEM | lower 3 SEM | gates |",
        "|---|---:|---:|---:|---|",
    ]
    for key, cell in cells.items():
        lines.append(
            f"| {key} | {cell['surrogate_headroom']:.3f} | "
            f"{cell['k20_joint_mean']:.3f} ± {cell['k20_joint_sem']:.3f} | "
            f"{cell['lower_3sem']:.3f} | "
            f"{'PASS' if cell['threshold_rejection_pass'] and cell['neighbour_stability_pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "The pivot is supported by high-sample simulation evidence, not an "
            "analytic formula for the log-width likelihood. The certified "
            "benchmark track keeps exact full-data ceilings/floors and treats "
            "summary global KL as an estimator with uncertainty.",
            "",
        ]
    )
    (RESULTS / "01h_report.md").write_text("\n".join(lines), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
