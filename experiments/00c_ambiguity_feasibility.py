"""Stage-0 coherence audit of the inherited correction-amplitude class.

This is a diagnostic, not a performance experiment. It determines whether the
declared symmetric ``u in [-U,U]`` cells correspond to valid spectra over the
full lattice-size design. Unattainable cells block Experiment 01 rather than
being silently projected to the positivity boundary.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certinv.ambiguity import (  # noqa: E402
    correction_size,
    maximum_positive_correction,
    negative_ratio_boundary,
    symmetric_u_limit,
)
from certinv.baselines import DESIGN  # noqa: E402
from certinv.testbed import SpectralParameters  # noqa: E402


ALPHAS = tuple(np.linspace(0.35, 0.65, 7))
OMEGAS = tuple(np.linspace(0.3, 2.5, 12))
LEGACY_U_GRID = (0.5, 1.0, 4.0)
RESULTS = ROOT / "results"


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    strict = symmetric_u_limit(
        alpha_values=ALPHAS,
        omega_values=OMEGAS,
        design=DESIGN,
        denominator_margin=1e-6,
    )
    legacy_margin_cells = []
    for alpha in ALPHAS:
        for omega in OMEGAS:
            maximum = maximum_positive_correction(
                alpha=alpha,
                omega=omega,
                denominator_margin=1e-3,
            )
            boundary_ratio = negative_ratio_boundary(
                omega, denominator_margin=1e-3
            )
            achieved_at_boundary = correction_size(
                SpectralParameters(
                    alpha=alpha,
                    correction_ratio=boundary_ratio,
                    omega=omega,
                )
            )
            legacy_margin_cells.append(
                {
                    "alpha": alpha,
                    "omega": omega,
                    "max_positive_u": maximum,
                    "boundary_ratio": boundary_ratio,
                    "achieved_at_boundary": achieved_at_boundary,
                    "requested_grid_feasible": {
                        str(U): bool(U <= maximum) for U in LEGACY_U_GRID
                    },
                }
            )
    infeasible = {
        str(U): sum(not cell["requested_grid_feasible"][str(U)] for cell in legacy_margin_cells)
        for U in LEGACY_U_GRID
    }
    all_cells = len(legacy_margin_cells)
    report = {
        "experiment": "00c_ambiguity_feasibility",
        "model": "S(k)=A*k^(-(1+2alpha))/(1+rho*k^omega)",
        "design": list(DESIGN),
        "alpha_grid": list(ALPHAS),
        "omega_grid": list(OMEGAS),
        "strict_margin_audit": strict,
        "legacy_margin": 1e-3,
        "legacy_cells": legacy_margin_cells,
        "infeasible_cell_count_by_requested_U": infeasible,
        "cell_count": all_cells,
        "blocking_finding": True,
        "finding": (
            "The inherited symmetric U grid is not a valid field-level "
            "ambiguity class. Positive u requires rho<0 and many requests "
            "exceed the largest correction compatible with positivity over "
            "the full design. Experiment 01 must adopt a new declared class."
        ),
    }
    (RESULTS / "00c_ambiguity.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    limiting = strict["limiting_cell"]
    lines = [
        "# Experiment 00c — ambiguity-class feasibility",
        "",
        "Status: **BLOCKING COHERENCE FINDING**",
        "",
        "The inherited symmetric correction grid is not a valid field-level "
        "ambiguity class when spectral positivity is enforced over every "
        "observed lattice size.",
        "",
        f"The largest symmetric bound valid on the audit grid is "
        f"`U = {strict['symmetric_u_limit']:.6f}`. The limiting cell is "
        f"`alpha={limiting['alpha']:.3f}, omega={limiting['omega']:.3f}`.",
        "",
        "| requested U | infeasible cells | total cells |",
        "|---:|---:|---:|",
    ]
    for U in LEGACY_U_GRID:
        lines.append(f"| {U:g} | {infeasible[str(U)]} | {all_cells} |")
    lines.extend(
        [
            "",
            "Positive `u` requires a negative correction coefficient and is "
            "bounded by the spectral pole. The legacy inversion silently "
            "returned its boundary for unattainable requests, so nominally "
            "different positive amplitudes could represent the same model.",
            "",
            "## Required disposition",
            "",
            "Experiment 01 is blocked on an explicit class choice: a "
            "one-sided physically stable rational class, a much smaller "
            "symmetric rational class, or a reparameterized positive "
            "log-spectrum class. No floor or headroom ratio should be run on "
            "the inherited `U={0.5,1,4}` labels.",
            "",
        ]
    )
    (RESULTS / "00c_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("blocking finding: inherited U grid infeasible")
    print(f"strict symmetric U limit: {strict['symmetric_u_limit']:.6f}")
    print(f"infeasible cells: {infeasible}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
