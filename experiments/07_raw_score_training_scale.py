"""Experiment 07 — double raw score-training steps from 600 to 1200.

Everything else matches Experiment 06. Gates: all five certificates remain
PSD/nonleaking with <10% matrix disagreement, and mean information fraction
exceeds the Experiment-06 mean 0.050054. Failure keeps the shorter budget.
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
REFERENCE = 0.05005402939996684


def path(seed):
    return RESULTS / f"07_raw_score_seed{seed}.json"


def run_seed(seed, force=False):
    if path(seed).exists() and not force:
        return json.loads(path(seed).read_text())
    import torch
    torch.set_num_threads(1)
    model, trace = train_raw_score(
        TASK, POINT, bottleneck_dim=3, n_steps=1_200, batch_size=64, seed=seed
    )
    cert = certify_raw_representation(
        model, TASK, POINT, n=12_000, seed=1_700_000 + seed
    )
    result = {
        "seed": seed,
        "mean_last_100_loss": float(np.mean(trace.losses[-100:])),
        "information_fraction": cert.information_fraction,
        "minimum_eigenvalue": cert.minimum_induced_eigenvalue,
        "relative_matrix_disagreement": cert.relative_matrix_disagreement,
        "data_processing_violation": cert.data_processing_violation,
    }
    path(seed).write_text(json.dumps(result, indent=2) + "\n")
    print(f"seed={seed}: q={cert.information_fraction}", flush=True)
    return result


def aggregate():
    records = [json.loads(path(seed).read_text()) for seed in SEEDS]
    valid = all(
        item["information_fraction"] is not None
        and item["minimum_eigenvalue"] > 0
        and not item["data_processing_violation"]
        for item in records
    )
    agreement = all(item["relative_matrix_disagreement"] < 0.10 for item in records)
    q = np.asarray([item["information_fraction"] for item in records if item["information_fraction"] is not None])
    mean = float(q.mean()) if q.size else None
    sem = float(q.std(ddof=1) / np.sqrt(q.size)) if q.size > 1 else None
    improvement = mean is not None and mean > REFERENCE
    gates = {
        "G-07-1": {"pass": bool(valid), "criterion": "all certificates PSD/nonleaking"},
        "G-07-2": {"pass": bool(agreement), "criterion": "all matrix disagreements <10%"},
        "G-07-3": {"pass": bool(improvement), "criterion": "mean q exceeds 600-step reference"},
    }
    passed = all(item["pass"] for item in gates.values())
    report = {
        "experiment": "07_raw_score_training_scale",
        "steps": 1200,
        "information_fraction_mean": mean,
        "information_fraction_sem": sem,
        "reference_600_step_mean": REFERENCE,
        "gates": gates,
        "pass": passed,
        "training_budget_disposition": "1200" if passed else "600",
    }
    (RESULTS / "07_raw_score_training_scale.json").write_text(json.dumps(report, indent=2) + "\n")
    (RESULTS / "07_report.md").write_text(
        f"# Experiment 07 — raw score training scale\n\nOverall: **{'PASS' if passed else 'FAIL'}**\n\nMean q: `{mean}` ± `{sem}`.\n"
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
