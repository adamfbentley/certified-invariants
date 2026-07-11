"""Exact full-field Le Cam geometry for the log-correction class.

All returned ``separation`` values are parameter separations, not risks. At
joint KL <= 1/2, Pinsker plus the two-point reduction gives a squared-error
minimax lower bound ``MSE >= separation**2 / 16`` and hence
``RMSE >= separation / 4``. The conversion is stored explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .baselines import DESIGN
from .structured import reference_wavenumber
from .testbed import k_grid


@dataclass(frozen=True)
class ConfusionGap:
    separation: float
    kl: float
    amplitude_difference: float
    correction_first: float
    omega_first: float
    correction_second: float
    omega_second: float
    optimizer_values: tuple[float, ...]


@dataclass(frozen=True)
class LeCamFloor:
    correction_bound: float
    sample_replicates: int
    separation: float
    joint_kl: float
    rmse_lower_bound: float
    mse_lower_bound: float
    least_favourable_pair: ConfusionGap
    saturated_at_alpha_span: bool


def _stacked_modes(design: Sequence[int | float]) -> tuple[np.ndarray, np.ndarray]:
    k_ref = reference_wavenumber(design)
    values = np.concatenate([k_grid(L)[1] for L in design])
    return values, values / k_ref


def _profile_amplitude(base_log_ratio: np.ndarray, amplitude_bound: float) -> float:
    # Stable log(mean(exp(base_log_ratio))).
    maximum = float(np.max(base_log_ratio))
    log_mean_exp = maximum + np.log(np.mean(np.exp(base_log_ratio - maximum)))
    return float(np.clip(-log_mean_exp, -2.0 * amplitude_bound, 2.0 * amplitude_bound))


def raw_confusion_gap(
    separation: float,
    correction_bound: float,
    *,
    design: Sequence[int | float] = DESIGN,
    omega_bounds: tuple[float, float] = (0.3, 2.5),
    amplitude_bound: float = float(np.log(10.0)),
    n_starts: int = 24,
    seed: int = 0,
    warm_starts: Sequence[Sequence[float]] = (),
) -> ConfusionGap:
    """Minimize exact full-field KL at a fixed alpha separation."""

    if not 0.0 <= separation <= 1.0:
        raise ValueError("separation must lie between zero and one")
    if correction_bound < 0.0:
        raise ValueError("correction_bound must be non-negative")
    if n_starts < 1:
        raise ValueError("n_starts must be positive")
    k, normalized = _stacked_modes(design)
    log_k = np.log(k)
    rng = np.random.default_rng(seed)

    def evaluate(values: np.ndarray) -> tuple[float, float]:
        b1, omega1, b2, omega2 = values
        base = (
            2.0 * separation * log_k
            + b1 * normalized**omega1
            - b2 * normalized**omega2
        )
        amplitude_difference = _profile_amplitude(base, amplitude_bound)
        log_ratio = amplitude_difference + base
        kl = float(np.sum(np.exp(log_ratio) - 1.0 - log_ratio))
        return kl, amplitude_difference

    bounds = [
        (-correction_bound, correction_bound),
        omega_bounds,
        (-correction_bound, correction_bound),
        omega_bounds,
    ]
    starts = [np.asarray(start, dtype=float) for start in warm_starts]
    midpoint = 0.5 * (omega_bounds[0] + omega_bounds[1])
    starts.extend(
        [
            np.asarray([0.0, midpoint, 0.0, midpoint]),
            np.asarray([-correction_bound, omega_bounds[0], correction_bound, omega_bounds[0]]),
            np.asarray([correction_bound, omega_bounds[1], -correction_bound, omega_bounds[1]]),
        ]
    )
    while len(starts) < n_starts:
        starts.append(
            np.asarray(
                [
                    rng.uniform(-correction_bound, correction_bound),
                    rng.uniform(*omega_bounds),
                    rng.uniform(-correction_bound, correction_bound),
                    rng.uniform(*omega_bounds),
                ]
            )
        )

    best_value = np.inf
    best_parameters = None
    optimizer_values = []
    for start in starts:
        result = minimize(
            lambda values: evaluate(values)[0],
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-9},
        )
        value = float(result.fun)
        optimizer_values.append(value)
        if value < best_value:
            best_value = value
            best_parameters = np.asarray(result.x)
    assert best_parameters is not None
    best_kl, amplitude_difference = evaluate(best_parameters)
    return ConfusionGap(
        separation=separation,
        kl=best_kl,
        amplitude_difference=amplitude_difference,
        correction_first=float(best_parameters[0]),
        omega_first=float(best_parameters[1]),
        correction_second=float(best_parameters[2]),
        omega_second=float(best_parameters[3]),
        optimizer_values=tuple(optimizer_values),
    )


def raw_le_cam_floor(
    correction_bound: float,
    *,
    sample_replicates: int = 1,
    alpha_span: float = 0.30,
    joint_kl_threshold: float = 0.5,
    tolerance: float = 2.5e-4,
    n_starts: int = 24,
    seed: int = 0,
) -> LeCamFloor:
    """Find the largest indistinguishable separation in the alpha interval."""

    if sample_replicates < 1:
        raise ValueError("sample_replicates must be positive")
    if alpha_span <= 0.0:
        raise ValueError("alpha_span must be positive")
    cache: dict[float, ConfusionGap] = {}

    def joint_gap(separation: float) -> float:
        key = round(float(separation), 12)
        if key not in cache:
            nearest = min(cache, key=lambda existing: abs(existing - key), default=None)
            warm = []
            if nearest is not None:
                previous = cache[nearest]
                warm.append(
                    [
                        previous.correction_first,
                        previous.omega_first,
                        previous.correction_second,
                        previous.omega_second,
                    ]
                )
            cache[key] = raw_confusion_gap(
                separation,
                correction_bound,
                n_starts=n_starts,
                seed=seed,
                warm_starts=warm,
            )
        return sample_replicates * cache[key].kl

    if joint_gap(alpha_span) <= joint_kl_threshold:
        separation = alpha_span
        saturated = True
    else:
        lower, upper = 0.0, alpha_span
        while upper - lower > tolerance:
            middle = 0.5 * (lower + upper)
            if joint_gap(middle) <= joint_kl_threshold:
                lower = middle
            else:
                upper = middle
        separation = 0.5 * (lower + upper)
        joint_gap(separation)
        saturated = False
    key = min(cache, key=lambda existing: abs(existing - separation))
    pair = cache[key]
    joint_kl = sample_replicates * pair.kl
    return LeCamFloor(
        correction_bound=correction_bound,
        sample_replicates=sample_replicates,
        separation=separation,
        joint_kl=joint_kl,
        rmse_lower_bound=separation / 4.0,
        mse_lower_bound=separation**2 / 16.0,
        least_favourable_pair=pair,
        saturated_at_alpha_span=saturated,
    )

