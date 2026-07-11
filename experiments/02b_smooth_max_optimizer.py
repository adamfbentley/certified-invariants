"""Experiment 02b — fixed smooth-max optimizer after 02/02a failures.

Only optimizer changes. Gates are identical in substance to 02a:
improve on hard max, CV<25%, beat constant-.5 worst MSE 0.0225, and preserve
coarse/fine grid ordering. This is the final planned minimax optimizer attempt
before the preregistered Bayes-training/worst-case-evaluation fallback.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from certinv.benchmark import BenchmarkTask  # noqa: E402
from certinv.training import evaluate_summary_risk, train_summary_smooth_max  # noqa: E402


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
SEEDS = tuple(range(5))
RESULTS = ROOT / "results"


def path(seed):
    return RESULTS / f"02b_smooth_max_seed{seed}.json"


def run_seed(seed, force=False):
    if path(seed).exists() and not force:
        return json.loads(path(seed).read_text())
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    model, trace = train_summary_smooth_max(
        TASK,
        bottleneck_dim=3,
        n_steps=1_200,
        samples_per_cell=8,
        adversary_density=3,
        temperature=0.005,
        seed=seed,
    )
    coarse = evaluate_summary_risk(
        model, TASK, grid_density=3, n_per_cell=300, seed=820_000 + seed
    )
    fine = evaluate_summary_risk(
        model, TASK, grid_density=5, n_per_cell=300, seed=830_000 + seed
    )
    result = {
        "seed": seed,
        "temperature": 0.005,
        "trace": {
            "initial_loss": trace.losses[0],
            "final_loss": trace.losses[-1],
            "mean_last_100": float(np.mean(trace.losses[-100:])),
        },
        "risk_grid_3": {
            "mean": coarse.mean_risk,
            "worst": coarse.worst_risk,
            "worst_point": asdict(coarse.worst_point),
        },
        "risk_grid_5": {
            "mean": fine.mean_risk,
            "worst": fine.worst_risk,
            "worst_point": asdict(fine.worst_point),
        },
    }
    path(seed).write_text(json.dumps(result, indent=2) + "\n")
    print(f"seed={seed}: worst5={fine.worst_risk:.6f}", flush=True)
    return result


def aggregate():
    records = [json.loads(path(seed).read_text()) for seed in SEEDS]
    initial = json.loads((RESULTS / "02_summary_benchmark.json").read_text())
    hardmax = initial["summaries"]["minimax"]["worst_risk_mean"]
    bayes = initial["summaries"]["bayes"]["worst_risk_mean"]
    worst = np.asarray([record["risk_grid_5"]["worst"] for record in records])
    mean = float(worst.mean())
    sem = float(worst.std(ddof=1) / np.sqrt(len(worst)))
    cv = float(worst.std(ddof=1) / mean)
    refinement = all(
        record["risk_grid_5"]["worst"] >= 0.9 * record["risk_grid_3"]["worst"]
        for record in records
    )
    gates = {
        "G-02b-1": {"pass": bool(mean < hardmax), "criterion": "mean worst risk below failed hard max"},
        "G-02b-2": {"pass": bool(cv < 0.25), "criterion": "worst-risk CV <25%"},
        "G-02b-3": {"pass": bool(mean <= 0.0225), "criterion": "mean worst MSE <= constant-.5 baseline"},
        "G-02b-4": {"pass": bool(refinement), "criterion": "fine-grid worst >=0.9 coarse-grid worst"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    fallback = not passed
    report = {
        "experiment": "02b_smooth_max_optimizer",
        "seeds": list(SEEDS),
        "worst_risk_mean": mean,
        "worst_risk_sem": sem,
        "worst_risk_cv": cv,
        "hardmax_mean": hardmax,
        "group_dro_mean": json.loads((RESULTS / "02a_group_dro.json").read_text())["worst_risk_mean"],
        "bayes_mean": bayes,
        "constant_baseline": 0.0225,
        "gates": gates,
        "pass": passed,
        "fallback_triggered": fallback,
        "fallback": "BAYES_TRAINING_PLUS_WORST_CASE_EVALUATION" if fallback else None,
    }
    (RESULTS / "02b_smooth_max.json").write_text(json.dumps(report, indent=2) + "\n")
    (RESULTS / "02b_report.md").write_text(
        "\n".join(
            [
                "# Experiment 02b — smooth-max optimizer",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                f"Worst MSE: `{mean:.6f} ± {sem:.6f}` (CV `{cv:.3f}`).",
                f"Bayes: `{bayes:.6f}`; hard max: `{hardmax:.6f}`; constant: `0.022500`.",
                "",
                f"Fallback triggered: **{fallback}**.",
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
