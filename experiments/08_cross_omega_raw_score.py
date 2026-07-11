"""Experiment 08 — cross-omega raw score-certificate scorecard.

This is a frozen generalization of Experiment 06.  Every omega uses the same
local point, B=0.25 task, 3D raw bottleneck, 600 training steps, five seeds,
and 12,000 independent certificate samples.  Omega=1 reuses Experiment 06.

Per-omega certification gates are deliberately unchanged: all five runs must
be finite, PSD/nonleaking, and have cross-moment/prediction-matrix disagreement
below 10%.  The analytic principal-angle comparison is descriptive: with only
five fixed task cells it is not promoted to a discovery claim.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

import numpy as np
from scipy.stats import spearmanr


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from certinv.benchmark import BenchmarkTask, ParameterPoint  # noqa: E402
from certinv.certification import certify_raw_representation  # noqa: E402
from certinv.ceilings import structured_local_ceiling  # noqa: E402
from certinv.training import train_raw_score  # noqa: E402


OMEGAS = (0.3, 0.5, 1.0, 1.5, 2.5)
SEEDS = tuple(range(5))
POINT = ParameterPoint(0.5, 0.0, 0.1)
RESULTS = ROOT / "results"


def omega_tag(omega: float) -> str:
    return f"{omega:g}".replace(".", "p")


def task_for(omega: float) -> BenchmarkTask:
    return BenchmarkTask(
        f"fixed-omega-{omega:g}-B-0.25", omega=omega, correction_bound=0.25
    )


def seed_path(omega: float, seed: int) -> pathlib.Path:
    return RESULTS / f"08_raw_score_omega{omega_tag(omega)}_seed{seed}.json"


def _reuse_experiment_06(seed: int, force: bool) -> dict | None:
    destination = seed_path(1.0, seed)
    source = RESULTS / f"06_raw_score_seed{seed}.json"
    if force or destination.exists() or not source.exists():
        return None
    old = json.loads(source.read_text())
    cert = old["certificate"]
    record = {
        "omega": 1.0,
        "seed": seed,
        "configuration_source": "Experiment 06 exact reuse",
        "training": old["training"],
        "certificate": cert,
    }
    destination.write_text(json.dumps(record, indent=2) + "\n")
    return record


def run_seed(omega: float, seed: int, force: bool = False) -> dict:
    if omega not in OMEGAS:
        raise ValueError(f"omega must be one of {OMEGAS}")
    path = seed_path(omega, seed)
    if path.exists() and not force:
        return json.loads(path.read_text())
    if omega == 1.0 and not force:
        reused = _reuse_experiment_06(seed, force)
        if reused is not None:
            return reused

    import torch

    torch.set_num_threads(1)
    task = task_for(omega)
    model, trace = train_raw_score(
        task,
        POINT,
        bottleneck_dim=3,
        n_steps=600,
        batch_size=64,
        seed=seed,
    )
    cert = certify_raw_representation(
        model,
        task,
        POINT,
        n=12_000,
        seed=1_800_000 + 10_000 * OMEGAS.index(omega) + seed,
    )
    record = {
        "omega": omega,
        "seed": seed,
        "configuration_source": "Experiment 08",
        "training": {
            "initial_loss": trace.losses[0],
            "final_loss": trace.losses[-1],
            "mean_last_100": float(np.mean(trace.losses[-100:])),
        },
        "certificate": {
            "full_effective_information": cert.full_effective_information,
            "induced_effective_information": cert.induced_effective_information,
            "information_fraction": cert.information_fraction,
            "prediction_information_fraction": cert.prediction_information_fraction,
            "minimum_eigenvalue": cert.minimum_induced_eigenvalue,
            "relative_matrix_disagreement": cert.relative_matrix_disagreement,
            "data_processing_violation": cert.data_processing_violation,
        },
    }
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"omega={omega:g} seed={seed}: "
        f"loss={record['training']['mean_last_100']:.4f} "
        f"q={cert.information_fraction} eig={cert.minimum_induced_eigenvalue:.6g}",
        flush=True,
    )
    return record


def summarize_omega(omega: float) -> dict:
    records = [json.loads(seed_path(omega, seed).read_text()) for seed in SEEDS]
    finite = all(
        np.isfinite(record["training"]["final_loss"]) for record in records
    )
    valid_records = [
        record
        for record in records
        if record["certificate"]["information_fraction"] is not None
        and record["certificate"]["minimum_eigenvalue"] > 0.0
        and not record["certificate"]["data_processing_violation"]
    ]
    agreements = [
        record["certificate"]["relative_matrix_disagreement"]
        for record in valid_records
    ]
    q = np.asarray(
        [record["certificate"]["information_fraction"] for record in valid_records]
    )
    ceiling = structured_local_ceiling(
        POINT.to_model(omega=omega), design=task_for(omega).design
    )
    gates = {
        "finite": bool(finite),
        "all_five_psd_nonleaking": len(valid_records) == len(SEEDS),
        "valid_matrix_disagreement_below_10pct": bool(
            agreements and max(agreements) < 0.10
        ),
    }
    return {
        "omega": omega,
        "valid_certificate_count": len(valid_records),
        "information_fraction_mean": float(q.mean()) if q.size else None,
        "information_fraction_sem": (
            float(q.std(ddof=1) / np.sqrt(q.size)) if q.size > 1 else None
        ),
        "analytic": {
            "raw_alpha_information": ceiling.raw_target_information,
            "effective_alpha_information": ceiling.effective_target_information,
            "nuisance_retained_fraction": ceiling.retained_fraction,
            "principal_angle_degrees": ceiling.principal_angle_degrees,
            "fisher_condition_number": ceiling.fisher_condition_number,
        },
        "gates": gates,
        "pass": all(gates.values()),
    }


def aggregate() -> dict:
    cells = [summarize_omega(omega) for omega in OMEGAS]
    comparable = [
        cell for cell in cells if cell["information_fraction_mean"] is not None
    ]
    if len(comparable) >= 3:
        correlation = spearmanr(
            [cell["analytic"]["principal_angle_degrees"] for cell in comparable],
            [cell["information_fraction_mean"] for cell in comparable],
        )
        rho = float(correlation.statistic)
        pvalue = float(correlation.pvalue)
    else:
        rho = pvalue = None
    passed = all(cell["pass"] for cell in cells)
    report = {
        "experiment": "08_cross_omega_raw_score",
        "frozen_configuration": {
            "point": {"alpha": 0.5, "log_amplitude": 0.0, "correction": 0.1},
            "correction_bound": 0.25,
            "bottleneck_dim": 3,
            "training_steps": 600,
            "batch_size": 64,
            "certificate_n": 12_000,
            "seeds": list(SEEDS),
        },
        "cells": cells,
        "descriptive_principal_angle_spearman_rho": rho,
        "descriptive_principal_angle_spearman_pvalue": pvalue,
        "correlation_status": "descriptive_not_discovery_claim",
        "pass": passed,
    }
    (RESULTS / "08_cross_omega_raw_score.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# Experiment 08 — cross-omega raw score certificates",
        "",
        f"Overall all-cell gate: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| omega | analytic angle | Ieff/Iaa | valid seeds | learned q ± SEM | status |",
        "|---:|---:|---:|---:|---:|:---:|",
    ]
    for cell in cells:
        q = cell["information_fraction_mean"]
        sem = cell["information_fraction_sem"]
        q_text = "n/a" if q is None else f"{q:.5f} ± {sem:.5f}"
        lines.append(
            f"| {cell['omega']:g} | "
            f"{cell['analytic']['principal_angle_degrees']:.4f}° | "
            f"{cell['analytic']['nuisance_retained_fraction']:.6g} | "
            f"{cell['valid_certificate_count']}/5 | {q_text} | "
            f"{'PASS' if cell['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            f"Descriptive Spearman correlation (angle vs learned q): `{rho}` "
            f"(`p={pvalue}`). This five-cell comparison is an audit diagnostic, "
            "not a discovery claim.",
            "",
            "A failed cell remains in the scorecard; no exponent-specific tuning "
            "or selective seed removal is permitted.",
            "",
        ]
    )
    (RESULTS / "08_report.md").write_text("\n".join(lines))
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--omega", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        return 0 if aggregate()["pass"] else 1
    if args.omega is None or args.seed is None:
        parser.error("provide --omega and --seed, or --aggregate")
    run_seed(args.omega, args.seed, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
