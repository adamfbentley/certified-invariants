"""Experiment 01e — exploratory global headroom via lognormal surrogate.

This experiment does NOT satisfy the exact summary-likelihood requirement.
It locates candidate least-favourable pairs using exact width moments and a
moment-matched lognormal approximation.

Preregistered surrogate gates:

G-01e-1 data-processing sanity
    Surrogate summary separation >= exact raw separation in every cell.
G-01e-2 class nesting
    Summary separation is nondecreasing in B at fixed m.
G-01e-3 sample monotonicity
    Summary separation is nonincreasing in m at fixed B.
G-01e-4 threshold accuracy
    Every nonsaturated surrogate floor has |joint KL - 0.5| < 0.02.

Even if all gates pass, the pathway decision remains PROVISIONAL pending
higher-fidelity likelihood checks at the reported least-favourable pairs.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certinv.summary_surrogate import surrogate_le_cam_floor  # noqa: E402


BOUNDS = (0.0, 0.1, 0.25, 0.5, 1.0)
REPLICATES = (1, 6, 24)
RESULTS = ROOT / "results"
RAW_PATH = RESULTS / "01a_raw_minimax.json"
PROGRESS_PATH = RESULTS / "01e_progress.json"


def main() -> int:
    raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))["table"]
    progress = {}
    if PROGRESS_PATH.exists():
        progress = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    for bound in BOUNDS:
        progress.setdefault(str(bound), {})
        for replicates in REPLICATES:
            if str(replicates) in progress[str(bound)]:
                continue
            floor = surrogate_le_cam_floor(
                bound,
                sample_replicates=replicates,
                n_starts=16,
                seed=800_000 + int(100 * bound) + replicates,
            )
            progress[str(bound)][str(replicates)] = asdict(floor)
            PROGRESS_PATH.write_text(
                json.dumps(progress, indent=2) + "\n", encoding="utf-8"
            )
            raw_separation = raw[str(bound)][str(replicates)]["separation"]
            print(
                f"B={bound:g} m={replicates}: summary={floor.separation:.6f} "
                f"raw={raw_separation:.6f} "
                f"headroom={floor.separation/raw_separation:.3f}",
                flush=True,
            )

    table = progress
    data_processing = all(
        table[str(bound)][str(m)]["separation"]
        >= raw[str(bound)][str(m)]["separation"] - 2.5e-4
        for bound in BOUNDS
        for m in REPLICATES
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
    threshold = all(
        entry["saturated_at_alpha_span"] or abs(entry["joint_kl"] - 0.5) < 0.02
        for by_m in table.values()
        for entry in by_m.values()
    )
    gates = {
        "G-01e-1": {"pass": bool(data_processing), "criterion": "summary separation >= exact raw separation"},
        "G-01e-2": {"pass": bool(nesting), "criterion": "summary separation nondecreasing in B"},
        "G-01e-3": {"pass": bool(sample_monotonicity), "criterion": "summary separation nonincreasing in m"},
        "G-01e-4": {"pass": bool(threshold), "criterion": "nonsaturated |joint KL-0.5| < 0.02"},
    }
    passed = all(gate["pass"] for gate in gates.values())
    headrooms = [
        table[str(bound)][str(m)]["separation"] / raw[str(bound)][str(m)]["separation"]
        for bound in BOUNDS
        for m in REPLICATES
    ]
    report = {
        "experiment": "01e_summary_surrogate_headroom",
        "status": "SURROGATE_PASS" if passed else "SURROGATE_FAIL",
        "exact_certificate": False,
        "bounds": list(BOUNDS),
        "replicate_counts": list(REPLICATES),
        "summary_table": table,
        "raw_table_source": "results/01a_raw_minimax.json",
        "headroom_ratios": headrooms,
        "median_headroom": float(__import__("numpy").median(headrooms)),
        "gates": gates,
        "pass": passed,
        "decision": "PROVISIONAL_ONLY",
    }
    (RESULTS / "01e_summary_surrogate_headroom.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Experiment 01e — surrogate global headroom",
        "",
        f"Surrogate status: **{'PASS' if passed else 'FAIL'}**",
        "",
        "This is not an exact certificate. The pathway decision remains provisional.",
        "",
        "| B | m | exact raw separation | surrogate summary separation | ratio |",
        "|---:|---:|---:|---:|---:|",
    ]
    for bound in BOUNDS:
        for m in REPLICATES:
            raw_value = raw[str(bound)][str(m)]["separation"]
            summary_value = table[str(bound)][str(m)]["separation"]
            lines.append(
                f"| {bound:g} | {m} | {raw_value:.6f} | {summary_value:.6f} | "
                f"{summary_value/raw_value:.3f} |"
            )
    lines.extend(
        [
            "",
            f"Median surrogate headroom: `{report['median_headroom']:.3f}x`.",
            "",
            "Next gate: validate the candidate least-favourable pairs with a "
            "higher-fidelity width likelihood before recording a Stage-0 pathway decision.",
            "",
        ]
    )
    (RESULTS / "01e_report.md").write_text("\n".join(lines), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
