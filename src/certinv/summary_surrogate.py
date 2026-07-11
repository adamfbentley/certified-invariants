"""Moment-matched lognormal surrogate for log-width global geometry.

This module is exploratory infrastructure, not an exact certificate. For each
lattice size, width is a weighted sum of independent unit exponentials. Its
mean and variance are exact; a lognormal distribution is then matched to those
two moments. The resulting Gaussian log-width KL is useful for finding
candidate least-favourable pairs that can later be checked with an exact or
simulation-certified summary likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .baselines import DESIGN
from .structured import LogCorrectionParameters, reference_wavenumber, spectrum
from .testbed import k_grid


@dataclass(frozen=True)
class SurrogateGap:
    separation: float
    kl: float
    alpha_first: float
    amplitude_difference: float
    correction_first: float
    omega_first: float
    correction_second: float
    omega_second: float
    optimizer_values: tuple[float, ...]


@dataclass(frozen=True)
class SurrogateFloor:
    correction_bound: float
    sample_replicates: int
    separation: float
    joint_kl: float
    rmse_lower_bound_if_surrogate_were_exact: float
    least_favourable_pair: SurrogateGap
    saturated_at_alpha_span: bool


def width_moments(
    L: int | float,
    params: LogCorrectionParameters,
    *,
    k_ref: float,
) -> tuple[float, float]:
    """Exact mean and variance of one field's mean-square width."""

    _, k = k_grid(L)
    weights = 2.0 * spectrum(k, params, k_ref=k_ref) / int(L)
    return float(np.sum(weights)), float(np.sum(weights**2))


def matched_logwidth_normal(
    L: int | float,
    params: LogCorrectionParameters,
    *,
    k_ref: float,
) -> tuple[float, float]:
    """Mean and variance of the two-moment matched normal for log width."""

    mean, variance = width_moments(L, params, k_ref=k_ref)
    log_variance = float(np.log1p(variance / mean**2))
    log_mean = float(np.log(mean) - 0.5 * log_variance)
    return log_mean, log_variance


def surrogate_kl_design(
    design: Sequence[int | float],
    first: LogCorrectionParameters,
    second: LogCorrectionParameters,
) -> float:
    """KL between independent moment-matched normal log-width summaries."""

    k_ref = reference_wavenumber(design)
    total = 0.0
    for L in design:
        mean1, variance1 = matched_logwidth_normal(L, first, k_ref=k_ref)
        mean2, variance2 = matched_logwidth_normal(L, second, k_ref=k_ref)
        total += 0.5 * (
            np.log(variance2 / variance1)
            + (variance1 + (mean1 - mean2) ** 2) / variance2
            - 1.0
        )
    return float(total)


def surrogate_confusion_gap(
    separation: float,
    correction_bound: float,
    *,
    design: Sequence[int | float] = DESIGN,
    alpha_interval: tuple[float, float] = (0.35, 0.65),
    omega_bounds: tuple[float, float] = (0.3, 2.5),
    amplitude_bound: float = float(np.log(10.0)),
    n_starts: int = 24,
    seed: int = 0,
    warm_starts: Sequence[Sequence[float]] = (),
) -> SurrogateGap:
    """Minimize surrogate summary KL at a fixed alpha separation."""

    if separation < 0.0 or separation > alpha_interval[1] - alpha_interval[0]:
        raise ValueError("separation lies outside the alpha interval")
    if correction_bound < 0.0:
        raise ValueError("correction_bound must be non-negative")
    k_ref = reference_wavenumber(design)
    rng = np.random.default_rng(seed)

    def shapes(values: np.ndarray):
        alpha1, b1, omega1, b2, omega2 = values
        first = LogCorrectionParameters(alpha1, correction=b1, omega=omega1)
        second = LogCorrectionParameters(
            alpha1 + separation, correction=b2, omega=omega2
        )
        first_shape = [matched_logwidth_normal(L, first, k_ref=k_ref) for L in design]
        second_shape = [matched_logwidth_normal(L, second, k_ref=k_ref) for L in design]
        return first, second, first_shape, second_shape

    def evaluate(values: np.ndarray) -> tuple[float, float]:
        _, _, first_shape, second_shape = shapes(values)
        differences = np.asarray(
            [first_shape[index][0] - second_shape[index][0] for index in range(len(design))]
        )
        variance2 = np.asarray([item[1] for item in second_shape])
        amplitude_difference = float(
            np.clip(
                -np.sum(differences / variance2) / np.sum(1.0 / variance2),
                -2.0 * amplitude_bound,
                2.0 * amplitude_bound,
            )
        )
        total = 0.0
        for index in range(len(design)):
            variance1 = first_shape[index][1]
            total += 0.5 * (
                np.log(variance2[index] / variance1)
                + (
                    variance1
                    + (amplitude_difference + differences[index]) ** 2
                )
                / variance2[index]
                - 1.0
            )
        return float(total), amplitude_difference

    alpha_bounds = (alpha_interval[0], alpha_interval[1] - separation)
    bounds = [
        alpha_bounds,
        (-correction_bound, correction_bound),
        omega_bounds,
        (-correction_bound, correction_bound),
        omega_bounds,
    ]
    midpoint_alpha = 0.5 * (alpha_bounds[0] + alpha_bounds[1])
    midpoint_omega = 0.5 * (omega_bounds[0] + omega_bounds[1])
    starts = [np.asarray(start, dtype=float) for start in warm_starts]
    starts.extend(
        [
            np.asarray([midpoint_alpha, 0.0, midpoint_omega, 0.0, midpoint_omega]),
            np.asarray(
                [
                    alpha_bounds[0],
                    -correction_bound,
                    omega_bounds[0],
                    correction_bound,
                    omega_bounds[0],
                ]
            ),
            np.asarray(
                [
                    alpha_bounds[1],
                    correction_bound,
                    omega_bounds[1],
                    -correction_bound,
                    omega_bounds[1],
                ]
            ),
        ]
    )
    while len(starts) < n_starts:
        starts.append(np.asarray([rng.uniform(*bound) for bound in bounds]))

    best = np.inf
    best_parameters = None
    values_seen = []
    for start in starts:
        result = minimize(
            lambda values: evaluate(values)[0],
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-9},
        )
        value = float(result.fun)
        values_seen.append(value)
        if value < best:
            best = value
            best_parameters = np.asarray(result.x)
    assert best_parameters is not None
    best_kl, amplitude_difference = evaluate(best_parameters)
    return SurrogateGap(
        separation=separation,
        kl=best_kl,
        alpha_first=float(best_parameters[0]),
        amplitude_difference=amplitude_difference,
        correction_first=float(best_parameters[1]),
        omega_first=float(best_parameters[2]),
        correction_second=float(best_parameters[3]),
        omega_second=float(best_parameters[4]),
        optimizer_values=tuple(values_seen),
    )


def surrogate_le_cam_floor(
    correction_bound: float,
    *,
    sample_replicates: int = 1,
    alpha_span: float = 0.30,
    threshold: float = 0.5,
    tolerance: float = 2.5e-4,
    n_starts: int = 24,
    seed: int = 0,
) -> SurrogateFloor:
    cache: dict[float, SurrogateGap] = {}

    def joint_gap(separation: float) -> float:
        key = round(float(separation), 12)
        if key not in cache:
            nearest = min(cache, key=lambda old: abs(old - key), default=None)
            warm = []
            if nearest is not None:
                old = cache[nearest]
                warm.append(
                    [
                        old.alpha_first,
                        old.correction_first,
                        old.omega_first,
                        old.correction_second,
                        old.omega_second,
                    ]
                )
            cache[key] = surrogate_confusion_gap(
                separation,
                correction_bound,
                n_starts=n_starts,
                seed=seed,
                warm_starts=warm,
            )
        return sample_replicates * cache[key].kl

    if joint_gap(alpha_span) <= threshold:
        separation = alpha_span
        saturated = True
    else:
        lower, upper = 0.0, alpha_span
        while upper - lower > tolerance:
            middle = 0.5 * (lower + upper)
            if joint_gap(middle) <= threshold:
                lower = middle
            else:
                upper = middle
        separation = 0.5 * (lower + upper)
        joint_gap(separation)
        saturated = False
    key = min(cache, key=lambda old: abs(old - separation))
    pair = cache[key]
    return SurrogateFloor(
        correction_bound=correction_bound,
        sample_replicates=sample_replicates,
        separation=separation,
        joint_kl=sample_replicates * pair.kl,
        rmse_lower_bound_if_surrogate_were_exact=separation / 4.0,
        least_favourable_pair=pair,
        saturated_at_alpha_span=saturated,
    )

