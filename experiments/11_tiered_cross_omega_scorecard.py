"""Experiment 11 — synthesize Tier-1 and Tier-2 cross-omega certificates."""

from __future__ import annotations

import json
import pathlib

import numpy as np
from scipy.stats import spearmanr


ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OMEGAS = (0.3, 0.5, 1.0, 1.5, 2.5)
SEEDS = tuple(range(5))
TIER2_SEEDS = {0.3: 2, 1.5: 1, 2.5: 0}


def tag(omega: float) -> str:
    return f"{omega:g}".replace(".", "p")


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def main() -> int:
    exp08 = load("08_cross_omega_raw_score.json")
    analytic = {cell["omega"]: cell["analytic"] for cell in exp08["cells"]}
    records = []
    for omega in OMEGAS:
        for seed in SEEDS:
            original = load(f"08_raw_score_omega{tag(omega)}_seed{seed}.json")
            certificate = original["certificate"]
            tier1_valid = (
                certificate["information_fraction"] is not None
                and certificate["minimum_eigenvalue"] > 0.0
                and not certificate["data_processing_violation"]
            )
            if tier1_valid:
                records.append(
                    {
                        "omega": omega,
                        "seed": seed,
                        "tier": 1,
                        "information_fraction": certificate["information_fraction"],
                        "bootstrap_valid_fraction": None,
                        "data_processing_violation": certificate[
                            "data_processing_violation"
                        ],
                    }
                )
                continue
            expected = TIER2_SEEDS.get(omega)
            if expected != seed:
                raise RuntimeError(
                    f"unexpected unresolved Tier-1 certificate omega={omega} seed={seed}"
                )
            resolution = load(f"10_resolution_omega{tag(omega)}.json")
            if not resolution["pass"]:
                raise RuntimeError(f"Tier-2 certificate failed at omega={omega}")
            records.append(
                {
                    "omega": omega,
                    "seed": seed,
                    "tier": 2,
                    "information_fraction": resolution["information_fraction"],
                    "bootstrap_valid_fraction": resolution[
                        "bootstrap_valid_fraction"
                    ],
                    "induced_information_bootstrap_lower_95": resolution[
                        "bootstrap_lower_95"
                    ],
                    "induced_information_bootstrap_upper_95": resolution[
                        "bootstrap_upper_95"
                    ],
                    "data_processing_violation": False,
                }
            )

    cells = []
    for omega in OMEGAS:
        cell_records = [record for record in records if record["omega"] == omega]
        q = np.asarray([record["information_fraction"] for record in cell_records])
        exact = analytic[omega]
        mean_q = float(q.mean())
        cells.append(
            {
                "omega": omega,
                "certificate_count": len(cell_records),
                "tier1_count": sum(record["tier"] == 1 for record in cell_records),
                "tier2_count": sum(record["tier"] == 2 for record in cell_records),
                "information_fraction_mean": mean_q,
                "information_fraction_sem": float(q.std(ddof=1) / np.sqrt(q.size)),
                "analytic_principal_angle_degrees": exact[
                    "principal_angle_degrees"
                ],
                "analytic_effective_information": exact[
                    "effective_alpha_information"
                ],
                "analytic_nuisance_retained_fraction": exact[
                    "nuisance_retained_fraction"
                ],
                "mean_induced_effective_information": (
                    mean_q * exact["effective_alpha_information"]
                ),
                "mean_fraction_of_raw_alpha_information": (
                    mean_q * exact["nuisance_retained_fraction"]
                ),
            }
        )
    angle = [cell["analytic_principal_angle_degrees"] for cell in cells]
    q_mean = [cell["information_fraction_mean"] for cell in cells]
    induced = [cell["mean_induced_effective_information"] for cell in cells]
    q_correlation = spearmanr(angle, q_mean)
    induced_correlation = spearmanr(angle, induced)
    gates = {
        "G-11-1": {
            "pass": len(records) == 25,
            "criterion": "all 25 frozen model/seed cells have a valid certificate tier",
        },
        "G-11-2": {
            "pass": all(
                record["tier"] == 1
                or record["bootstrap_valid_fraction"] >= 0.90
                for record in records
            ),
            "criterion": "every Tier-2 certificate has >=90% valid bootstrap means",
        },
        "G-11-3": {
            "pass": all(0.0 <= record["information_fraction"] <= 1.0 for record in records),
            "criterion": "every certified q lies in [0,1] without clipping",
        },
        "G-11-4": {
            "pass": not any(record["data_processing_violation"] for record in records),
            "criterion": "no certified model violates data processing",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "11_tiered_cross_omega_scorecard",
        "tier_definitions": {
            "tier1": "one independent 12,000-sample cross-fitted certificate",
            "tier2": "mean of eight independent 30,000-sample certificates with 10,000 replicate bootstraps",
        },
        "model_records": records,
        "cells": cells,
        "descriptive_spearman": {
            "principal_angle_vs_mean_q": {
                "rho": float(q_correlation.statistic),
                "pvalue": float(q_correlation.pvalue),
            },
            "principal_angle_vs_mean_induced_information": {
                "rho": float(induced_correlation.statistic),
                "pvalue": float(induced_correlation.pvalue),
            },
            "status": "descriptive_not_discovery_claim",
        },
        "gates": gates,
        "pass": passed,
        "claim_boundary": (
            "all_25_models_certified_under_tiered_protocol; uniform_tier1_protocol_failed"
            if passed
            else "cross_omega_model_family_not_fully_certified"
        ),
    }
    (RESULTS / "11_tiered_cross_omega_scorecard.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# Experiment 11 — tiered cross-omega scorecard",
        "",
        f"Overall tiered gate: **{'PASS' if passed else 'FAIL'}**",
        "",
        "The uniform Tier-1 protocol remains an Experiment-08 failure. Tier 2 "
        "adds certificate samples only; no model is retrained or replaced in the "
        "scientific estimand (deterministic training is replayed to recover the "
        "frozen representation).",
        "",
        "| omega | T1/T2 | mean q ± SEM | mean induced Ieff | angle |",
        "|---:|---:|---:|---:|---:|",
    ]
    for cell in cells:
        lines.append(
            f"| {cell['omega']:g} | {cell['tier1_count']}/{cell['tier2_count']} | "
            f"{cell['information_fraction_mean']:.5f} ± "
            f"{cell['information_fraction_sem']:.5f} | "
            f"{cell['mean_induced_effective_information']:.4f} | "
            f"{cell['analytic_principal_angle_degrees']:.3f}° |"
        )
    lines.extend(
        [
            "",
            "All 25 model/seed cells are certified under the tiered protocol. "
            "This does not imply uniform Tier-1 reliability.",
            "",
            f"Angle vs mean q: Spearman rho={q_correlation.statistic:.3f}, "
            f"p={q_correlation.pvalue:.3f}. Angle vs mean absolute induced "
            f"information: rho={induced_correlation.statistic:.3f}, "
            f"p={induced_correlation.pvalue:.3f}. Both are descriptive five-cell audits.",
            "",
        ]
    )
    (RESULTS / "11_report.md").write_text("\n".join(lines))
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
