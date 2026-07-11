"""Experiment 02a — optimizer repair after Experiment 02 failure.

Change only the minimax optimizer: replace per-step hard-max updates with an
exponentiated-gradient group-DRO adversary. Task, model, bottleneck, steps,
seeds, and evaluation grids remain fixed.

Preregistered gates:

G-02a-1 improvement over failed hard max
    Mean density-5 worst risk is lower than Experiment 02 hard-max mean.
G-02a-2 seed stability
    Worst-risk coefficient of variation is <25%.
G-02a-3 constant-estimator sanity
    Mean worst risk is <=0.0225, the exact worst MSE of constant alpha_hat=.5
    on alpha in [.35,.65].
G-02a-4 grid refinement
    Density-5 worst risk is not more than 10% below density-3 for any seed.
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
from certinv.training import evaluate_summary_risk, train_summary_group_dro  # noqa: E402


TASK = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
SEEDS = tuple(range(5))
RESULTS = ROOT / "results"


def path(seed):
    return RESULTS / f"02a_group_dro_seed{seed}.json"


def run_seed(seed: int, force: bool = False):
    if path(seed).exists() and not force:
        return json.loads(path(seed).read_text())
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    model, trace, weights = train_summary_group_dro(
        TASK,
        bottleneck_dim=3,
        n_steps=1_200,
        samples_per_cell=8,
        adversary_density=3,
        adversary_rate=10.0,
        seed=seed,
    )
    coarse = evaluate_summary_risk(
        model, TASK, grid_density=3, n_per_cell=300, seed=800_000 + seed
    )
    fine = evaluate_summary_risk(
        model, TASK, grid_density=5, n_per_cell=300, seed=810_000 + seed
    )
    result = {
        "seed": seed,
        "trace": {
            "initial_loss": trace.losses[0],
            "final_loss": trace.losses[-1],
            "mean_last_100": float(np.mean(trace.losses[-100:])),
        },
        "adversary": {
            "minimum_weight": float(weights.min()),
            "maximum_weight": float(weights.max()),
            "effective_cell_count": float(1.0 / np.sum(weights**2)),
            "entropy": float(-np.sum(weights * np.log(weights))),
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
    print(
        f"seed={seed}: worst5={fine.worst_risk:.6f} "
        f"effective_cells={result['adversary']['effective_cell_count']:.2f}",
        flush=True,
    )
    return result


def aggregate():
    records = [json.loads(path(seed).read_text()) for seed in SEEDS]
    initial = json.loads((RESULTS / "02_summary_benchmark.json").read_text())
    hardmax = initial["summaries"]["minimax"]["worst_risk_mean"]
    worst = np.asarray([record["risk_grid_5"]["worst"] for record in records])
    mean = float(worst.mean())
    sem = float(worst.std(ddof=1) / np.sqrt(len(worst)))
    cv = float(worst.std(ddof=1) / mean)
    refinement = all(
        record["risk_grid_5"]["worst"] >= 0.9 * record["risk_grid_3"]["worst"]
        for record in records
    )
    gates = {
        "G-02a-1": {"pass": bool(mean < hardmax), "criterion": "mean worst risk below failed hard max"},
        "G-02a-2": {"pass": bool(cv < 0.25), "criterion": "worst-risk CV <25%"},
        "G-02a-3": {"pass": bool(mean <= 0.0225), "criterion": "mean worst MSE <= constant-.5 baseline 0.0225"},
        "G-02a-4": {"pass": bool(refinement), "criterion": "fine-grid worst >=0.9 coarse-grid worst"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "02a_group_dro_optimizer",
        "seeds": list(SEEDS),
        "worst_risk_mean": mean,
        "worst_risk_sem": sem,
        "worst_risk_cv": cv,
        "failed_hardmax_mean": hardmax,
        "bayes_mean": initial["summaries"]["bayes"]["worst_risk_mean"],
        "constant_baseline": 0.0225,
        "gates": gates,
        "pass": passed,
    }
    (RESULTS / "02a_group_dro.json").write_text(json.dumps(report, indent=2) + "\n")
    (RESULTS / "02a_report.md").write_text(
        "\n".join(
            [
                "# Experiment 02a — group-DRO optimizer",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                f"Group-DRO worst MSE: `{mean:.6f} ± {sem:.6f}` (CV `{cv:.3f}`).",
                f"Failed hard-max mean: `{hardmax:.6f}`.",
                f"Bayes mean: `{report['bayes_mean']:.6f}`.",
                "Constant-.5 baseline: `0.022500`.",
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
