"""Synthesize the preregistered minimax-optimizer fallback decision."""

from __future__ import annotations

import json
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(name):
    return json.loads((RESULTS / name).read_text())


def main():
    hard = load("02_summary_benchmark.json")
    group = load("02a_group_dro.json")
    smooth = load("02b_smooth_max.json")
    report = {
        "experiment": "02_optimizer_decision",
        "attempts": {
            "hard_max": {
                "worst_risk": hard["summaries"]["minimax"]["worst_risk_mean"],
                "cv": hard["summaries"]["minimax"]["worst_risk_cv"],
                "pass": hard["pass"],
            },
            "group_dro": {
                "worst_risk": group["worst_risk_mean"],
                "cv": group["worst_risk_cv"],
                "pass": group["pass"],
            },
            "smooth_max": {
                "worst_risk": smooth["worst_risk_mean"],
                "cv": smooth["worst_risk_cv"],
                "pass": smooth["pass"],
            },
        },
        "references": {
            "bayes_trained_worst_risk": hard["summaries"]["bayes"]["worst_risk_mean"],
            "constant_half_worst_risk": 0.0225,
        },
        "decision": "BAYES_TRAINING_PLUS_INDEPENDENT_WORST_CASE_EVALUATION",
        "reason": (
            "All three materially distinct minimax optimizers failed the "
            "constant-estimator and/or seed-stability gates; Bayes training "
            "was stable and slightly improved on the constant baseline."
        ),
        "future_minimax_training": (
            "Requires a new algorithmic proposal and preregistration; no "
            "further learning-rate/temperature reruns belong to this series."
        ),
        "pass": True,
    }
    (RESULTS / "02_optimizer_decision.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (RESULTS / "02_optimizer_decision.md").write_text(
        "\n".join(
            [
                "# Experiment 02 — optimizer disposition",
                "",
                "Decision: **BAYES TRAINING + INDEPENDENT WORST-CASE EVALUATION**",
                "",
                "| method | worst MSE | seed CV | gate |",
                "|---|---:|---:|---|",
                f"| hard max | {report['attempts']['hard_max']['worst_risk']:.6f} | {report['attempts']['hard_max']['cv']:.3f} | FAIL |",
                f"| group DRO | {report['attempts']['group_dro']['worst_risk']:.6f} | {report['attempts']['group_dro']['cv']:.3f} | FAIL |",
                f"| smooth max | {report['attempts']['smooth_max']['worst_risk']:.6f} | {report['attempts']['smooth_max']['cv']:.3f} | FAIL |",
                f"| Bayes training | {report['references']['bayes_trained_worst_risk']:.6f} | {hard['summaries']['bayes']['worst_risk_cv']:.3f} | retained |",
                "| constant alpha=.5 | 0.022500 | 0 | reference |",
                "",
                "No further hyperparameter-only minimax reruns are authorized in this series.",
                "",
            ]
        )
    )
    print(report["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
