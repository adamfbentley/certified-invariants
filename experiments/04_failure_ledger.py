"""Build the durable failure ledger and first benchmark synthesis."""

from __future__ import annotations

import json
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(name):
    return json.loads((RESULTS / name).read_text())


def main():
    exp02 = load("02_summary_benchmark.json")
    exp02a = load("02a_group_dro.json")
    exp02b = load("02b_smooth_max.json")
    exp02d = load("02d_certificate_doubled.json")
    ledger = [
        {
            "id": "F-00c",
            "finding": "Inherited symmetric rational U grid infeasible",
            "disposition": "Replaced by positive normalized log-spectrum class",
            "status": "resolved_by_redesign",
        },
        {
            "id": "F-01c",
            "finding": "omega=2.5 summary Schur bootstrap unstable at 8 replicates",
            "disposition": "Doubled-replicate 01d passed",
            "status": "resolved_by_preregistered_replication",
        },
        {
            "id": "F-01f/01g",
            "finding": "Low-sample kNN summary KL disagreed with lognormal surrogate",
            "disposition": "High-sample 01h changed method/budget and passed pivot audit",
            "status": "resolved_by_higher_fidelity_validation",
        },
        {
            "id": "F-02",
            "finding": "Hard-max minimax training unstable and worse than Bayes",
            "metrics": {
                "worst_mse": exp02["summaries"]["minimax"]["worst_risk_mean"],
                "seed_cv": exp02["summaries"]["minimax"]["worst_risk_cv"],
            },
            "disposition": "Method retired",
            "status": "standing_negative",
        },
        {
            "id": "F-02a",
            "finding": "Exponentiated-gradient group DRO worse than hard max and constant",
            "metrics": {
                "worst_mse": exp02a["worst_risk_mean"],
                "seed_cv": exp02a["worst_risk_cv"],
            },
            "disposition": "Method retired",
            "status": "standing_negative",
        },
        {
            "id": "F-02b",
            "finding": "Smooth-max stable but worse than Bayes and constant",
            "metrics": {
                "worst_mse": exp02b["worst_risk_mean"],
                "seed_cv": exp02b["worst_risk_cv"],
            },
            "disposition": "Activated Bayes-training plus worst-case-evaluation fallback",
            "status": "standing_negative",
        },
        {
            "id": "F-02c/02d",
            "finding": "Bayes bottleneck induced-Fisher Schur below bootstrap PSD resolution",
            "metrics": {
                "valid_bootstrap_fraction": exp02d["valid_fraction"],
                "information_fraction_point_estimate": exp02d["information_fraction"],
            },
            "disposition": "Representation-information claim retired for this model/cell",
            "status": "standing_negative",
        },
        {
            "id": "F-05",
            "finding": "Score-directed width bottlenecks still failed all-seed PSD certification",
            "metrics": {
                "valid_seed_count": load("05_score_representation.json")["valid_certificate_count"],
                "valid_seed_mean_information_fraction": load("05_score_representation.json")["information_fraction_mean"],
            },
            "disposition": "Width representation claim remains retired; moved objective to raw fields",
            "status": "standing_negative",
        },
        {
            "id": "F-07",
            "finding": "Doubling raw score-training increased valid-seed mean q but lost all-seed PSD reliability",
            "metrics": {
                "valid_seed_mean_information_fraction": load("07_raw_score_training_scale.json")["information_fraction_mean"],
                "validated_default_steps": 600,
            },
            "disposition": "Retained 600-step Experiment-06 configuration",
            "status": "standing_negative",
        },
        {
            "id": "F-08",
            "finding": "Frozen raw score configuration failed all-seed PSD reliability in three of five omega cells",
            "metrics": {
                "passing_omega_cells": [0.5, 1.0],
                "failing_omega_cells": [0.3, 1.5, 2.5],
                "valid_seed_count_in_each_failed_cell": 4,
                "principal_angle_q_spearman_rho": load("08_cross_omega_raw_score.json")["descriptive_principal_angle_spearman_rho"],
                "principal_angle_q_spearman_pvalue": load("08_cross_omega_raw_score.json")["descriptive_principal_angle_spearman_pvalue"],
                "tier2_resolution_bootstrap_valid_fractions": {
                    "omega_0.3": load("10_resolution_omega0p3.json")["bootstrap_valid_fraction"],
                    "omega_1.5": load("10_resolution_omega1p5.json")["bootstrap_valid_fraction"],
                    "omega_2.5": load("10_resolution_omega2p5.json")["bootstrap_valid_fraction"],
                },
            },
            "disposition": "Tier-2 replication certifies the three failed models; uniform Tier-1 and hardness-tracking claims remain prohibited",
            "status": "resolved_at_tier2_tier1_limitation_stands",
        },
        {
            "id": "F-13",
            "finding": "Two near-ceiling spectral-power Tier-1 point estimates exceeded q=1",
            "metrics": {
                "tier1_q_seed2": load("13_spectral_power_seed2.json")["certificate"]["information_fraction"],
                "tier1_q_seed4": load("13_spectral_power_seed4.json")["certificate"]["information_fraction"],
                "tier2_q_seed2": load("14_near_ceiling_seed2.json")["information_fraction"],
                "tier2_q_seed4": load("14_near_ceiling_seed4.json")["information_fraction"],
            },
            "disposition": "Replicated intervals are ceiling-compatible; retain Tier-1 failure and validate architecture only under tiered protocol",
            "status": "resolved_at_tier2_tier1_limitation_stands",
        },
        {
            "id": "F-18",
            "finding": "A 3D shared encoder failed the full alpha-by-correction rectangle",
            "metrics": {
                "dimension3_worst_q_lower": load("18_shared_alpha_correction_encoder.json")["minimum_q_lower_bound_across_125"],
                "dimension6_worst_q_lower": next(
                    item["minimum_q_lower_across_125"]
                    for item in load("19_robust_bottleneck_dimension.json")["dimension_summaries"]
                    if item["dimension"] == 6
                ),
                "dimension9_worst_q_lower": next(
                    item["minimum_q_lower_across_125"]
                    for item in load("19_robust_bottleneck_dimension.json")["dimension_summaries"]
                    if item["dimension"] == 9
                ),
                "pooled_dimension6_worst_q_lower": next(
                    item["minimum_q_lower"]
                    for item in load("21_pooled_subspace_oracle.json")["dimension_summaries"]
                    if item["dimension"] == 6
                ),
                "population_optimized_dimension3_minimum_worst_q": next(
                    item["minimum_final_worst_q"]
                    for item in load("22_population_maximin_subspace.json")["dimension_summaries"]
                    if item["dimension"] == 3
                ),
            },
            "disposition": "3D/6D simulation-training failures stand; analytic and population objectives show robust 3D capacity, so the failure is optimizer/objective-specific",
            "status": "resolved_as_training_objective_failure",
        },
        {
            "id": "F-13",
            "finding": "Two near-ceiling spectral-power Tier-1 point estimates exceeded q=1",
            "metrics": {
                "tier1_q_seed2": load("13_spectral_power_seed2.json")["certificate"]["information_fraction"],
                "tier1_q_seed4": load("13_spectral_power_seed4.json")["certificate"]["information_fraction"],
                "tier2_q_seed2": load("14_near_ceiling_seed2.json")["information_fraction"],
                "tier2_q_seed4": load("14_near_ceiling_seed4.json")["information_fraction"],
            },
            "disposition": "Replicated intervals are ceiling-compatible; retain Tier-1 failure and validate architecture only under tiered protocol",
            "status": "resolved_at_tier2_tier1_limitation_stands",
        },
    ]
    synthesis = {
        "benchmark_task": "fixed-omega-1-B-0.25",
        "bayes_worst_mse": exp02["summaries"]["bayes"]["worst_risk_mean"],
        "bayes_worst_mse_sem": exp02["summaries"]["bayes"]["worst_risk_sem"],
        "constant_baseline_worst_mse": 0.0225,
        "optimizer_decision": "Bayes training plus independent worst-case evaluation",
        "representation_certificate": "retired for first bottleneck",
        "raw_score_representation": {
            "status": "PASS at omega=1; cross-omega generalization FAIL",
            "information_fraction_mean": load("06_raw_score_representation.json")["information_fraction_mean"],
            "information_fraction_sem": load("06_raw_score_representation.json")["information_fraction_sem"],
            "cross_omega_passing_cells": [0.5, 1.0],
            "cross_omega_failing_cells": [0.3, 1.5, 2.5],
            "tiered_scorecard": {
                "status": "PASS",
                "certified_model_seed_cells": 25,
                "tier1_cells": 22,
                "tier2_cells": 3,
                "mean_q_by_omega": {
                    str(cell["omega"]): cell["information_fraction_mean"]
                    for cell in load("11_tiered_cross_omega_scorecard.json")["cells"]
                },
            },
        },
        "spectral_power_representation": {
            "tier1_status": "FAIL due two point overshoots",
            "tiered_status": "PASS",
            "information_fraction_mean": load("13_spectral_power_encoder.json")["information_fraction_mean"],
            "information_fraction_sem": load("13_spectral_power_encoder.json")["information_fraction_sem"],
            "minimum_seed_fraction": load("13_spectral_power_encoder.json")["information_fraction_minimum"],
            "analytic_cross_omega_minimum_q_lower": load("16_cross_omega_spectral_encoder.json")["minimum_q_lower_bound_across_25"],
            "analytic_cross_omega_maximum_angle_degrees": load("16_cross_omega_spectral_encoder.json")["maximum_subspace_angle_across_25_degrees"],
            "architecture_gate": "within 20% of ceiling",
            "scope": "local fiducial encoders with point-specific normalization",
        },
        "shared_robust_representation": {
            "correction_only_dimension3": {
                "status": "PASS",
                "minimum_q_lower": load("17_shared_correction_encoder.json")["minimum_q_lower_bound_across_25"],
            },
            "alpha_correction_dimension3": {
                "status": "FAIL",
                "minimum_q_lower": load("18_shared_alpha_correction_encoder.json")["minimum_q_lower_bound_across_125"],
            },
            "declared_dimension_audit": load("19_robust_bottleneck_dimension.json")["dimension_summaries"],
            "simulation_trainer_smallest_pregistered_passing_dimension": 9,
            "population_optimized_dimension3_minimum_worst_q": next(
                item["minimum_final_worst_q"]
                for item in load("22_population_maximin_subspace.json")["dimension_summaries"]
                if item["dimension"] == 3
            ),
            "capacity_interpretation": "robust 3D subspace exists numerically; simulation objective fails",
        },
        "next_scientific_action": (
            "Translate the successful population smooth-max subspace objective "
            "back into simulation training for a shared 3D encoder."
        ),
    }
    output = {"failure_ledger": ledger, "first_benchmark_synthesis": synthesis}
    (RESULTS / "failure_ledger.json").write_text(json.dumps(output, indent=2) + "\n")
    lines = [
        "# Failure ledger",
        "",
        "Failures remain visible after successor experiments. A resolved failure is not rewritten as a pass.",
        "",
        "| id | finding | disposition | status |",
        "|---|---|---|---|",
    ]
    for item in ledger:
        lines.append(
            f"| {item['id']} | {item['finding']} | {item['disposition']} | {item['status']} |"
        )
    lines.extend(
        [
            "",
            "## First benchmark synthesis",
            "",
            f"Bayes-trained worst MSE: `{synthesis['bayes_worst_mse']:.6f} ± "
            f"{synthesis['bayes_worst_mse_sem']:.6f}`; constant-.5 reference: `0.022500`.",
            "",
            "All three attempted minimax optimizers failed external gates. The "
            "active method is Bayes training with an independent worst-case "
            "evaluator. The first bottleneck's induced-information certificate "
            "is retired; risk performance is retained in its separate ledger. "
            "A subsequent raw-field score-directed bottleneck passed all five "
            "certificates at omega=1 and retains 5.01% ± 1.47% of exact effective "
            "information. Its frozen cross-omega generalization passed only two "
            "of five exponent cells at the uniform Tier-1 budget. Higher-fidelity "
            "Tier-2 audits certify the three failed models, yielding 25/25 tiered "
            "certificates while preserving the Tier-1 reliability limitation.",
            "The physics-aligned spectral-power bottleneck then reaches 99.13% ± "
            "0.60% of effective information (minimum seed 96.97%). Two Tier-1 "
            "overshoots are retained as F-13; replicated audits validate the "
            "architecture gate under the tiered protocol. Analytic subspace "
            "certificates then give a minimum 99.983% lower bound across 25 "
            "omega/seed runs. This remains a local fiducial result, not yet a "
            "shared representation across the correction interval.",
            "A shared 3D encoder preserves at least 99.26% across correction b, "
            "but fails the full alpha-by-b rectangle. The preregistered capacity "
            "audit makes the weak objective pass at 9D, but pooled and direct "
            "population objectives recover near-perfect 6D and 3D subspaces. "
            "The scientific finding is an optimization-objective gap, not a "
            "robust representation-capacity limit.",
            "",
        ]
    )
    (RESULTS / "FAILURE_LEDGER.md").write_text("\n".join(lines))
    print("wrote failure ledger")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
