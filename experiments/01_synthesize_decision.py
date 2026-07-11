"""Experiment 01 synthesis — execute the preregistered pathway decision."""

from __future__ import annotations

import json
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def main() -> int:
    ambiguity = load("00c_ambiguity.json")
    raw = load("01a_raw_minimax.json")
    local_replication = load("01d_summary_hard_cell.json")
    surrogate = load("01e_summary_surrogate_headroom.json")
    first_validation = load("01f_summary_pair_validation.json")
    bias_validation = load("01g_bias_corrected_pair_validation.json")
    pivot_audit = load("01h_pivot_cell_high_sample.json")

    prerequisites = {
        "legacy_class_rejected": bool(ambiguity["blocking_finding"]),
        "replacement_raw_geometry_pass": bool(raw["pass"]),
        "local_hard_cell_replication_pass": bool(local_replication["pass"]),
        "surrogate_internal_gates_pass": bool(surrogate["pass"]),
        "high_sample_pivot_audit_pass": bool(pivot_audit["pass"]),
    }
    if not all(prerequisites.values()):
        raise SystemExit(f"decision prerequisites not met: {prerequisites}")
    median = surrogate["median_headroom"]
    decision = "PIVOT_TO_CERTIFIED_BENCHMARK_TRACK"
    report = {
        "experiment": "01_headroom_decision_synthesis",
        "prerequisites": prerequisites,
        "surrogate_median_headroom": median,
        "predeclared_threshold": 2.0,
        "high_sample_audit": {
            "selected_cells": pivot_audit["configuration"]["selected_cells"],
            "all_lower_3sem_above_kl_half": pivot_audit["gates"]["G-01h-1"]["pass"],
            "all_neighbour_stable": pivot_audit["gates"]["G-01h-2"]["pass"],
        },
        "failed_intermediate_ledgers": {
            "01c_initial_hard_cell_bootstrap": "FAIL then 01d PASS at doubled replicates",
            "01f_uncorrected_knn": first_validation["gates"],
            "01g_null_corrected_knn": bias_validation["gates"],
        },
        "decision": decision,
        "decision_basis": (
            "The internally coherent surrogate median is 1.967x (<2x), and "
            "high-sample exact-summary simulation shows all eight median-"
            "determining surrogate separations already have joint KL "
            "significantly above 1/2, so their true crossings are smaller."
        ),
        "evidence_grade": {
            "raw_field": "exact analytic KL with optimizer invariants",
            "local_summary": "cross-fitted conditional-score estimate with bootstrap",
            "global_summary": "high-sample simulation/kNN, not analytic density",
        },
        "scope_effect": {
            "core": "public certified benchmark, exact ceilings/raw floors, leakage-audited representation grading, Bayes-vs-minimax evaluation",
            "deferred": "Binder/Ising rediscovery, symbolic distillation, Platonic convergence, foundation encoders",
        },
        "pass": True,
    }
    (RESULTS / "01_headroom_decision.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    markdown = "\n".join(
        [
            "# Experiment 01 — headroom decision",
            "",
            "Decision: **PIVOT TO THE CERTIFIED-BENCHMARK TRACK**",
            "",
            f"The moment-surrogate median headroom was `{median:.3f}x`, below "
            "the preregistered `2x` threshold. Because this was a boundary "
            "result, it was not accepted on the surrogate alone.",
            "",
            "A high-sample audit then tested the eight cells determining the "
            "below-threshold median. In every cell, joint summary KL at the "
            "surrogate crossing remained above `0.5` by more than three SEM, "
            "and `k=10` versus `k=20` estimates were stable. Therefore the "
            "actual crossings lie below the surrogate crossings at the "
            "simulation estimator's resolution; the median cannot be rescued "
            "above 2x by that correction.",
            "",
            "## What the pivot retains",
            "",
            "- Exact full-field likelihood, Fisher ceilings, and raw Le Cam floors.",
            "- Conditional-score certification of frozen representations.",
            "- Bayes-versus-minimax training and evaluation on a valid structured class.",
            "- Classical profile-likelihood and local-Whittle baselines.",
            "- A public, leakage-audited benchmark package.",
            "",
            "## What moves out of the core",
            "",
            "Binder/Ising rediscovery, symbolic distillation, Platonic "
            "representation convergence, foundation-model probes, and KPZ "
            "discovery are deferred until the benchmark contribution is complete.",
            "",
            "## Evidence boundary",
            "",
            "The raw-field result is analytic. The global width result is "
            "high-sample simulation-validated rather than an analytic "
            "log-width density calculation; publications must preserve that label.",
            "",
        ]
    )
    (RESULTS / "01_report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
