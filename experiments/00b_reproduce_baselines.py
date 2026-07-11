"""G-00-4 — restart-safe multi-seed historical baseline reproduction.

The original gate compares prior-averaged estimator RMSE with local Fisher
scales.  Per docs/ESTIMANDS.md this is retained as a diagnostic, not called an
information fraction.  Five independent training seeds satisfy the uncertainty
protocol declared in experiment 00a.

Run one checkpointable seed:

    python experiments/00b_reproduce_baselines.py --seed 0

Aggregate after seeds 0..4 exist:

    python experiments/00b_reproduce_baselines.py --aggregate
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certinv.baselines import (  # noqa: E402
    evaluate_cnn,
    evaluate_summary_mlp,
    raw_local_rmse_scale,
    summary_local_rmse_scale,
    train_cnn,
    train_summary_mlp,
)


RESULTS = ROOT / "results"
REFERENCE_PATH = ROOT / "legacy" / "baseline_results_exp81.json"
N_STEPS = 4_000
BATCH_SIZE = 256
N_TEST = 4_000
REQUIRED_SEEDS = tuple(range(5))


def checkpoint_path(seed: int) -> pathlib.Path:
    return RESULTS / f"00b_seed{seed}.json"


def run_seed(seed: int, *, force: bool = False) -> dict:
    path = checkpoint_path(seed)
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    RESULTS.mkdir(exist_ok=True)
    raw_scale = raw_local_rmse_scale()
    summary_scale = summary_local_rmse_scale()

    started = time.time()
    mlp_started = time.time()
    mlp = train_summary_mlp(
        n_steps=N_STEPS, batch_size=BATCH_SIZE, seed=seed
    )
    mlp_evaluation = evaluate_summary_mlp(mlp, n_test=N_TEST, seed=seed)
    mlp_seconds = time.time() - mlp_started
    print(
        f"seed={seed} MLP rmse={mlp_evaluation.rmse:.9f} "
        f"ratio={mlp_evaluation.rmse / summary_scale:.6f} "
        f"seconds={mlp_seconds:.1f}",
        flush=True,
    )

    cnn_started = time.time()
    cnn = train_cnn(n_steps=N_STEPS, batch_size=BATCH_SIZE, seed=seed)
    cnn_evaluation = evaluate_cnn(cnn, n_test=N_TEST, seed=seed)
    cnn_seconds = time.time() - cnn_started
    print(
        f"seed={seed} CNN rmse={cnn_evaluation.rmse:.9f} "
        f"ratio={cnn_evaluation.rmse / raw_scale:.6f} "
        f"seconds={cnn_seconds:.1f}",
        flush=True,
    )

    result = {
        "experiment": "00b_G-00-4_historical_reproduction",
        "seed": seed,
        "configuration": {
            "n_steps": N_STEPS,
            "batch_size": BATCH_SIZE,
            "n_test": N_TEST,
            "torch_threads": 1,
            "regime": "nu2=0",
        },
        "local_scales": {
            "summary_delta_method": summary_scale,
            "raw_fisher": raw_scale,
        },
        "summary_mlp": {
            "rmse": mlp_evaluation.rmse,
            "ratio_to_local_scale": mlp_evaluation.rmse / summary_scale,
            "seconds": mlp_seconds,
        },
        "raw_cnn": {
            "rmse": cnn_evaluation.rmse,
            "ratio_to_local_scale": cnn_evaluation.rmse / raw_scale,
            "seconds": cnn_seconds,
        },
        "total_seconds": time.time() - started,
        "estimand_warning": (
            "Prior-averaged RMSE divided by a local scale is a historical "
            "diagnostic, not an induced-information fraction."
        ),
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return result


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "sem": float(array.std(ddof=1) / np.sqrt(array.size)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def aggregate() -> dict:
    missing = [seed for seed in REQUIRED_SEEDS if not checkpoint_path(seed).exists()]
    if missing:
        raise SystemExit(f"missing seed checkpoints: {missing}")
    records = [
        json.loads(checkpoint_path(seed).read_text(encoding="utf-8"))
        for seed in REQUIRED_SEEDS
    ]
    reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))["gate_b5"]
    reference_ratios = {
        "summary_mlp": reference["summary_mlp_ratio_to_summary_ceiling"],
        "raw_cnn": reference["cnn_ratio_to_raw_fim"],
    }
    ratios = {
        "summary_mlp": _summary(
            [record["summary_mlp"]["ratio_to_local_scale"] for record in records]
        ),
        "raw_cnn": _summary(
            [record["raw_cnn"]["ratio_to_local_scale"] for record in records]
        ),
    }
    gates = {}
    for model in ("summary_mlp", "raw_cnn"):
        target = reference_ratios[model]
        mean = ratios[model]["mean"]
        sem = ratios[model]["sem"]
        relative_difference = abs(mean / target - 1.0)
        lower, upper = 0.9 * target, 1.1 * target
        marginal = (mean - sem <= lower <= mean + sem) or (
            mean - sem <= upper <= mean + sem
        )
        gates[model] = {
            "reference_ratio": target,
            "relative_difference": relative_difference,
            "within_10_percent": relative_difference < 0.10,
            "marginal_within_one_sem": bool(marginal),
        }
    passed = all(item["within_10_percent"] for item in gates.values())
    status = "MARGINAL" if any(item["marginal_within_one_sem"] for item in gates.values()) else (
        "PASS" if passed else "FAIL"
    )
    report = {
        "experiment": "00b_G-00-4_historical_reproduction",
        "required_seeds": list(REQUIRED_SEEDS),
        "ratios": ratios,
        "gates": gates,
        "status": status,
        "pass": bool(passed and status != "MARGINAL"),
        "estimand_warning": records[0]["estimand_warning"],
    }
    (RESULTS / "00b_baselines.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# G-00-4 — historical baseline reproduction",
        "",
        f"Status: **{status}**",
        "",
        "These ratios are historical diagnostics, not information fractions.",
        "",
        "| model | inherited ratio | reproduced mean ± SEM | relative difference | gate |",
        "|---|---:|---:|---:|---|",
    ]
    for model, label in (("summary_mlp", "Summary MLP"), ("raw_cnn", "Raw CNN")):
        lines.append(
            f"| {label} | {reference_ratios[model]:.6f} | "
            f"{ratios[model]['mean']:.6f} ± {ratios[model]['sem']:.6f} | "
            f"{100 * gates[model]['relative_difference']:.2f}% | "
            f"{'PASS' if gates[model]['within_10_percent'] else 'FAIL'} |"
        )
    lines.extend(["", "Five independent training and evaluation seeds were used.", ""])
    (RESULTS / "00b_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        report = aggregate()
        return 0 if report["pass"] else 1
    if args.seed is None:
        parser.error("provide --seed N or --aggregate")
    run_seed(args.seed, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
