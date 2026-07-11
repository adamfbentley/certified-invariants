"""Declared and validated spectral ambiguity classes.

The inherited correction coordinate

    u = W2_full(L_min) / W2_leading(L_min) - 1

is convenient but not freely selectable. Positive ``u`` requires negative
``correction_ratio`` and is bounded by spectral positivity over the *entire*
design.  These helpers never silently saturate an unattainable request.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import brentq

from .baselines import DESIGN
from .testbed import SpectralParameters, exact_width_squared, k_grid, spectrum


@dataclass(frozen=True)
class CorrectionSolution:
    requested_u: float
    achieved_u: float
    correction_ratio: float
    positive_spectrum_margin: float


def minimum_spectral_denominator(
    params: SpectralParameters, design: Iterable[int | float] = DESIGN
) -> float:
    """Minimum value of ``1 + rho k**omega`` on an observed design."""

    minima = []
    for L in design:
        _, k = k_grid(L)
        minima.append(float(np.min(1.0 + params.correction_ratio * k**params.omega)))
    if not minima:
        raise ValueError("design must not be empty")
    return min(minima)


def validate_positive_spectrum(
    params: SpectralParameters,
    design: Iterable[int | float] = DESIGN,
    *,
    minimum_margin: float = 0.0,
) -> float:
    """Validate positivity and return the smallest denominator margin."""

    if minimum_margin < 0.0:
        raise ValueError("minimum_margin must be non-negative")
    margin = minimum_spectral_denominator(params, design)
    if margin <= minimum_margin:
        raise ValueError(
            f"spectral denominator margin {margin:.6g} is not above "
            f"required {minimum_margin:.6g}"
        )
    return margin


def correction_size(
    params: SpectralParameters,
    *,
    L_min: int = 32,
) -> float:
    """Exact relative width correction at ``L_min``."""

    leading = SpectralParameters(
        alpha=params.alpha,
        log_amplitude=params.log_amplitude,
        correction_ratio=0.0,
        omega=params.omega,
    )
    return exact_width_squared(L_min, params) / exact_width_squared(L_min, leading) - 1.0


def negative_ratio_boundary(
    omega: float,
    design: Iterable[int | float] = DESIGN,
    *,
    denominator_margin: float = 1e-6,
) -> float:
    """Most negative ratio allowed at a declared denominator margin."""

    if omega <= 0.0:
        raise ValueError("omega must be positive")
    if not 0.0 < denominator_margin < 1.0:
        raise ValueError("denominator_margin must lie strictly between zero and one")
    maxima = []
    for L in design:
        _, k = k_grid(L)
        maxima.append(float(np.max(k**omega)))
    if not maxima:
        raise ValueError("design must not be empty")
    return -(1.0 - denominator_margin) / max(maxima)


def maximum_positive_correction(
    *,
    alpha: float,
    omega: float,
    design: Sequence[int | float] = DESIGN,
    L_min: int = 32,
    denominator_margin: float = 1e-6,
) -> float:
    """Largest positive ``u`` feasible without crossing the margin."""

    ratio = negative_ratio_boundary(
        omega, design, denominator_margin=denominator_margin
    )
    params = SpectralParameters(
        alpha=alpha, correction_ratio=ratio, omega=omega
    )
    return correction_size(params, L_min=L_min)


def correction_ratio_from_u(
    u: float,
    *,
    alpha: float,
    omega: float,
    design: Sequence[int | float] = DESIGN,
    L_min: int = 32,
    denominator_margin: float = 1e-6,
    tolerance: float = 1e-11,
) -> CorrectionSolution:
    """Invert the width correction exactly or reject an infeasible request."""

    if not np.isfinite(u) or u <= -1.0:
        raise ValueError("u must be finite and greater than -1")

    def achieved(ratio: float) -> float:
        params = SpectralParameters(
            alpha=alpha, correction_ratio=ratio, omega=omega
        )
        return correction_size(params, L_min=L_min)

    if abs(u) <= tolerance:
        ratio = 0.0
    elif u > 0.0:
        lower = negative_ratio_boundary(
            omega, design, denominator_margin=denominator_margin
        )
        maximum = achieved(lower)
        if u > maximum + tolerance:
            raise ValueError(
                f"requested u={u:.6g} is infeasible; maximum is "
                f"{maximum:.6g} for alpha={alpha:.6g}, omega={omega:.6g}, "
                f"margin={denominator_margin:.3g}"
            )
        ratio = brentq(lambda value: achieved(value) - u, lower, 0.0, xtol=tolerance)
    else:
        lower, upper = 0.0, 1.0
        while achieved(upper) > u:
            upper *= 2.0
            if upper > 1e12:
                raise RuntimeError("failed to bracket negative correction size")
        ratio = brentq(lambda value: achieved(value) - u, lower, upper, xtol=tolerance)

    params = SpectralParameters(alpha=alpha, correction_ratio=ratio, omega=omega)
    actual = achieved(ratio)
    margin = validate_positive_spectrum(
        params, design, minimum_margin=denominator_margin * (1.0 - 1e-7)
    )
    if abs(actual - u) > max(tolerance * 10.0, abs(u) * 1e-9):
        raise RuntimeError(f"correction inversion residual too large: {actual - u}")
    return CorrectionSolution(u, actual, ratio, margin)


def symmetric_u_limit(
    *,
    alpha_values: Sequence[float],
    omega_values: Sequence[float],
    design: Sequence[int | float] = DESIGN,
    L_min: int = 32,
    denominator_margin: float = 1e-6,
) -> dict:
    """Return the largest symmetric ``[-U,U]`` valid on a parameter grid."""

    cells = []
    for alpha in alpha_values:
        for omega in omega_values:
            maximum = maximum_positive_correction(
                alpha=alpha,
                omega=omega,
                design=design,
                L_min=L_min,
                denominator_margin=denominator_margin,
            )
            cells.append({"alpha": alpha, "omega": omega, "max_positive_u": maximum})
    limiting = min(cells, key=lambda cell: cell["max_positive_u"])
    return {
        "symmetric_u_limit": limiting["max_positive_u"],
        "limiting_cell": limiting,
        "cells": cells,
        "denominator_margin": denominator_margin,
    }

