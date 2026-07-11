"""Experiment 01a — exact raw-field minimax geometry of candidate class.

Preregistered gates (declared before the table is run):

G-01a-1 class nesting
    At fixed replicate count m, the indistinguishable separation is
    nondecreasing in correction bound B.

G-01a-2 sample monotonicity
    At fixed B, the separation is nonincreasing in independent replicate
    count m.

G-01a-3 threshold accuracy
    Every nonsaturated floor has |m*KL - 0.5| < 0.02.

G-01a-4 parameter-set validity
    Every separation lies in the declared alpha span [0, 0.30], and every
    least-favourable correction lies in [-B,B].

The output distinguishes separation from risk and records the Pinsker/Le Cam
conversion RMSE >= separation/4 at KL <= 1/2.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certinv.minimax import raw_le_cam_floor  # noqa: E402


BOUNDS = (0.0, 0.1, 0.25, 0.5, 1.0)
REPLICATES = (1, 6, 24)
ALPHA_SPAN = 0.30
RESULTS = ROOT / "results"


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    table = {}
    for bound in BOUNDS:
        table[str(bound)] = {}
        for replicates in REPLICATES:
            floor = raw_le_cam_floor(
                bound,
                sample_replicates=replicates,
                alpha_span=ALPHA_SPAN,
                n_starts=24,
                seed=10_000 + int(100 * bound) + replicates,
            )
            table[str(bound)][str(replicates)] = asdict(floor)
            print(
                f"B={bound:g} m={replicates}: separation={floor.separation:.6f} "
                f"joint_KL={floor.joint_kl:.6f} "
                f"RMSE_LB={floor.rmse_lower_bound:.6f}",
                flush=True,
            )

    nesting = all(
        table[str(BOUNDS[index + 1])][str(m)]["separation"]
        >= table[str(BOUNDS[index])][str(m)]["separation"] - 2.5e-4
        for m in REPLICATES
        for index in range(len(BOUNDS) - 1)
    )
    sample_monotonicity = all(
        table[str(bound)][str(REPLICATES[index + 1])]["separation"]
        <= table[str(bound)][str(REPLICATES[index])]["separation"] + 2.5e-4
        for bound in BOUNDS
        for index in range(len(REPLICATES) - 1)
    )
    threshold_accuracy = all(
        entry["saturated_at_alpha_span"] or abs(entry["joint_kl"] - 0.5) < 0.02
        for by_m in table.values()
        for entry in by_m.values()
    )
    parameter_validity = True
    for bound in BOUNDS:
        for entry in table[str(bound)].values():
            pair = entry["least_favourable_pair"]
            parameter_validity &= 0.0 <= entry["separation"] <= ALPHA_SPAN
            parameter_validity &= abs(pair["correction_first"]) <= bound + 1e-8
            parameter_validity &= abs(pair["correction_second"]) <= bound + 1e-8

    gates = {
        "G-01a-1": {"pass": bool(nesting), "criterion": "separation nondecreasing in B"},
        "G-01a-2": {
            "pass": bool(sample_monotonicity),
            "criterion": "separation nonincreasing in m",
        },
        "G-01a-3": {
            "pass": bool(threshold_accuracy),
            "criterion": "nonsaturated |joint KL - 0.5| < 0.02",
        },
        "G-01a-4": {
            "pass": bool(parameter_validity),
            "criterion": "least-favourable pairs remain in declared bounds",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    report = {
        "experiment": "01a_raw_minimax_log_correction",
        "class": {
            "log_spectrum": "a0-(1+2alpha)log(k)+b(k/k_ref)^omega",
            "correction_bounds": list(BOUNDS),
            "omega_bounds": [0.3, 2.5],
            "log_amplitude_bound": float(__import__("numpy").log(10.0)),
            "alpha_interval": [0.35, 0.65],
        },
        "replicate_counts": list(REPLICATES),
        "loss_conversion": {
            "condition": "joint KL <= 1/2",
            "mse_lower_bound": "separation^2/16",
            "rmse_lower_bound": "separation/4",
            "basis": "two-point reduction plus Pinsker",
        },
        "table": table,
        "gates": gates,
        "pass": passed,
    }
    (RESULTS / "01a_raw_minimax.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Experiment 01a — exact raw-field minimax geometry",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| gate | criterion | outcome |",
        "|---|---|---|",
    ]
    for name, gate in gates.items():
        lines.append(
            f"| {name} | {gate['criterion']} | {'PASS' if gate['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "| B | m | indistinguishable separation | RMSE lower bound | joint KL |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for bound in BOUNDS:
        for replicates in REPLICATES:
            entry = table[str(bound)][str(replicates)]
            lines.append(
                f"| {bound:g} | {replicates} | {entry['separation']:.6f} | "
                f"{entry['rmse_lower_bound']:.6f} | {entry['joint_kl']:.6f} |"
            )
    lines.extend(
        [
            "",
            "`B` is the maximum absolute log-spectral correction on the observed band. "
            "The table is an exact full-field result for the declared Gaussian experiment. "
            "It is not yet the raw-vs-summary headroom result; that requires projection "
            "through the summary distribution or conditional-score estimation.",
            "",
        ]
    )
    (RESULTS / "01a_report.md").write_text("\n".join(lines), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
