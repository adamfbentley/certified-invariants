"""Experiment 20 — machine-check the v0.1 scientific release boundary."""

from __future__ import annotations

import json
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def main() -> int:
    task_manifest = load("task_manifest.json")
    failure_ledger = load("failure_ledger.json")
    gates = {
        "G-20-1": {
            "pass": load("09_release_validation.json")["pass"],
            "criterion": "isolated wheel build/install/smoke gate passes",
        },
        "G-20-2": {
            "pass": (
                task_manifest.get("task_count") == 25
                and len(task_manifest.get("tasks", [])) == 25
            ),
            "criterion": "frozen manifest contains 25 tasks",
        },
        "G-20-3": {
            "pass": load("12_exact_score_positive_control.json")["pass"],
            "criterion": "exact-score ceiling positive control passes",
        },
        "G-20-4": {
            "pass": load("16_cross_omega_spectral_encoder.json")["pass"],
            "criterion": "local spectral answer-key recovery passes across omega tasks",
        },
        "G-20-5": {
            "pass": load("17_shared_correction_encoder.json")["pass"],
            "criterion": "correction-shared encoder gate passes",
        },
        "G-20-6": {
            "pass": (
                not load("18_shared_alpha_correction_encoder.json")["pass"]
                and load("19_robust_bottleneck_dimension.json")["pass"]
            ),
            "criterion": "3D rectangle failure and declared dimension successor are both recorded",
        },
        "G-20-7": {
            "pass": any(
                item["id"] == "F-18"
                for item in failure_ledger["failure_ledger"]
            ),
            "criterion": "robust-compression failure remains in durable ledger",
        },
        "G-20-8": {
            "pass": (
                (ROOT / "docs" / "literature" / "overlap_2605.07720.md").exists()
                and "Pass 2" in (ROOT / "docs" / "literature" / "LOG.md").read_text()
            ),
            "criterion": "material-neighbour memo and logged release audit exist",
        },
        "G-20-9": {
            "pass": load("22_population_maximin_subspace.json")["pass"],
            "criterion": "population robust-subspace objective diagnoses the simulation-training gap",
        },
    }
    passed = all(gate["pass"] for gate in gates.values())
    blockers = {
        "external_publication": [
            "No project license has been selected or declared.",
            "The working tree contains mixed pre-existing and project changes; a clean version-control boundary has not been authorized.",
        ],
        "scientific_v0.1": [],
    }
    report = {
        "experiment": "20_release_synthesis",
        "scientific_alpha_ready": passed,
        "external_publication_ready": passed and not blockers["external_publication"],
        "gates": gates,
        "blockers": blockers,
        "cross_omega_shared_encoder": "deferred_estimand_expansion",
        "next_scientific_options": [
            "translate population smooth-max subspace objective into simulation training",
            "certify near-global maximin quality of the numerical 3D candidate",
            "enter non-Gaussian extension only after robust linear answer key",
        ],
        "pass": passed,
    }
    (RESULTS / "20_release_synthesis.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# v0.1 release synthesis",
        "",
        f"Scientific alpha boundary: **{'READY' if passed else 'NOT READY'}**",
        "",
        "External publication: **BLOCKED** pending a user-selected license and "
        "an authorized clean version-control boundary.",
        "",
        "Cross-omega encoder sharing is deferred because omega is a fixed task "
        "coordinate; adding it would change the estimand.",
        "",
        "See `docs/SCIENTIFIC_CONTRIBUTION_MAP.md` for evidence and claim boundaries.",
        "",
    ]
    (RESULTS / "RELEASE_READINESS.md").write_text("\n".join(lines))
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
