"""Experiment 01d — preregistered doubled-replicate hard-cell check.

Trigger: G-01c-4 failed at fixed omega=2.5 because only 65.8% of bootstrap
means had a valid nonnegative Schur complement.

Immutable replication criterion declared before running:

G-01d-1
    Combining the original eight independent matrices with eight new ones
    (16 total), at least 90% of 10,000 replicate-bootstrap means must have a
    valid nonnegative nuisance Schur complement. If this fails, the omega=2.5
    summary-information cell is retired from quantitative claims until a
    higher-precision estimator is designed; it is not repeatedly rerun.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
SOURCE = ROOT / "experiments" / "01c_summary_induced_information.py"
OMEGA = 2.5
TOTAL_REPLICATES = 16
BOOTSTRAPS = 10_000


def load_source():
    spec = importlib.util.spec_from_file_location("exp01c", SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    previous = json.loads(
        (RESULTS / "01c_summary_induced_information.json").read_text(encoding="utf-8")
    )
    original = np.asarray(previous["cells"][str(OMEGA)]["cross_moment_matrices"])
    if original.shape[0] != 8:
        raise RuntimeError("01c does not contain the expected eight original replicates")
    source = load_source()
    new = np.asarray(
        [source.run_replicate(OMEGA, replicate)[0] for replicate in range(8, 16)]
    )
    matrices = np.concatenate((original, new), axis=0)
    rng = np.random.default_rng(610_000)
    values = []
    invalid = 0
    from certinv.information import effective_information

    for _ in range(BOOTSTRAPS):
        sample = matrices[rng.integers(0, TOTAL_REPLICATES, TOTAL_REPLICATES)]
        try:
            values.append(
                effective_information(sample.mean(axis=0), target=0, nuisances=(1, 2))
            )
        except ValueError:
            invalid += 1
    values_array = np.asarray(values)
    valid_fraction = len(values) / BOOTSTRAPS
    passed = valid_fraction >= 0.90
    mean_matrix = matrices.mean(axis=0)
    point = effective_information(mean_matrix, target=0, nuisances=(1, 2))
    full = previous["cells"][str(OMEGA)]["full_effective_information"]
    report = {
        "experiment": "01d_summary_hard_cell_replication",
        "trigger": "G-01c-4 failure at omega=2.5",
        "omega_fixed": OMEGA,
        "original_replicates": 8,
        "new_replicates": 8,
        "total_replicates": TOTAL_REPLICATES,
        "bootstrap_resamples": BOOTSTRAPS,
        "valid_fraction": valid_fraction,
        "invalid_count": invalid,
        "induced_effective_information": point,
        "bootstrap_median": float(np.median(values_array)),
        "bootstrap_lower_95": float(np.quantile(values_array, 0.025)),
        "bootstrap_upper_95": float(np.quantile(values_array, 0.975)),
        "full_effective_information": full,
        "information_fraction": point / full,
        "local_rmse_scale_headroom": float(np.sqrt(full / point)),
        "gate": {
            "name": "G-01d-1",
            "criterion": ">=90% valid bootstrap Schur complements at 16 replicates",
            "pass": bool(passed),
        },
        "pass": bool(passed),
        "cross_moment_matrices": matrices.tolist(),
    }
    (RESULTS / "01d_summary_hard_cell.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    markdown = "\n".join(
        [
            "# Experiment 01d — hard-cell replication",
            "",
            f"Overall: **{'PASS' if passed else 'FAIL'}**",
            "",
            f"At fixed `omega=2.5`, `{100*valid_fraction:.2f}%` of 10,000 "
            "bootstrap means had a valid Schur complement after doubling "
            "the independent replicate count from 8 to 16.",
            "",
            f"Estimated summary effective information: `{point:.6f}` "
            f"(95% bootstrap interval `[{report['bootstrap_lower_95']:.6f}, "
            f"{report['bootstrap_upper_95']:.6f}]`).",
            "",
            f"Local information-scale headroom: `{report['local_rmse_scale_headroom']:.3f}x`.",
            "",
        ]
    )
    (RESULTS / "01d_report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
