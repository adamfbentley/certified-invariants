"""Classical oracle baselines for the structured Gaussian experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize

from .baselines import DESIGN
from .structured import LogCorrectionParameters, reference_wavenumber
from .structured import fisher_information_design, score_modes
from .information import effective_information, efficient_score_coefficients
from .testbed import k_grid


@dataclass(frozen=True)
class ProfileMLE:
    alpha: float
    log_amplitude: float
    correction: float
    omega: float
    negative_log_likelihood: float
    optimizer_values: tuple[float, ...]


@dataclass(frozen=True)
class LocalWhittleEstimate:
    alpha: float
    z: float
    profiled_log_amplitude: float
    objective: float
    mode_count: int
    maximum_wavenumber: float


@dataclass(frozen=True)
class EfficientOneStepEstimate:
    alpha: float
    center_alpha: float
    efficient_information_per_replicate: float
    replicate_count: int
    standardized_update: float


@dataclass(frozen=True)
class LogPeriodogramEstimate:
    alpha: float
    z: float
    correction_coefficient: float
    intercept: float
    mode_count: int
    maximum_wavenumber: float


def _validated_modes(
    modes_by_size: Mapping[int, ArrayLike], design: Sequence[int | float]
) -> dict[int, np.ndarray]:
    result = {}
    sample_count = None
    for L_value in design:
        L = int(L_value)
        if L not in modes_by_size:
            raise ValueError(f"missing modes for L={L}")
        modes = np.asarray(modes_by_size[L])
        if modes.ndim == 1:
            modes = modes[None, :]
        expected = k_grid(L)[1].size
        if modes.ndim != 2 or modes.shape[1] != expected:
            raise ValueError(f"modes for L={L} must have shape (n,{expected})")
        if sample_count is None:
            sample_count = modes.shape[0]
        elif modes.shape[0] != sample_count:
            raise ValueError("all lattice sizes need the same replicate count")
        result[L] = modes
    return result


def profile_mle(
    modes_by_size: Mapping[int, ArrayLike],
    *,
    correction_bound: float,
    design: Sequence[int | float] = DESIGN,
    alpha_interval: tuple[float, float] = (0.35, 0.65),
    amplitude_bound: float = float(np.log(10.0)),
    omega: float | None = None,
    omega_bounds: tuple[float, float] = (0.3, 2.5),
    n_starts: int = 12,
    seed: int = 0,
) -> ProfileMLE:
    """Exact profile MLE, analytically profiling the log amplitude."""

    if correction_bound < 0.0:
        raise ValueError("correction_bound must be non-negative")
    if n_starts < 1:
        raise ValueError("n_starts must be positive")
    observations = _validated_modes(modes_by_size, design)
    k_ref = reference_wavenumber(design)
    mode_count = sum(values.size for values in observations.values())

    def unpack(values: np.ndarray) -> tuple[float, float, float]:
        if omega is None:
            return float(values[0]), float(values[1]), float(values[2])
        return float(values[0]), float(values[1]), float(omega)

    def evaluate(values: np.ndarray) -> tuple[float, float]:
        alpha, correction, omega_value = unpack(values)
        log_shape_sum = 0.0
        scaled_power_sum = 0.0
        for L_value in design:
            L = int(L_value)
            _, k = k_grid(L)
            normalized = k / k_ref
            log_shape = (
                -(1.0 + 2.0 * alpha) * np.log(k)
                + correction * normalized**omega_value
            )
            log_shape_sum += observations[L].shape[0] * float(np.sum(log_shape))
            scaled_power_sum += float(
                np.sum(
                    np.abs(observations[L]) ** 2
                    / (L * np.exp(log_shape)[None, :])
                )
            )
        log_amplitude = float(
            np.clip(np.log(scaled_power_sum / mode_count), -amplitude_bound, amplitude_bound)
        )
        negative_log_likelihood = (
            mode_count * log_amplitude
            + log_shape_sum
            + np.exp(-log_amplitude) * scaled_power_sum
        )
        return float(negative_log_likelihood), log_amplitude

    if omega is None:
        bounds = [alpha_interval, (-correction_bound, correction_bound), omega_bounds]
        midpoint = np.asarray(
            [
                0.5 * sum(alpha_interval),
                0.0,
                0.5 * sum(omega_bounds),
            ]
        )
    else:
        if not omega_bounds[0] <= omega <= omega_bounds[1]:
            raise ValueError("fixed omega lies outside omega_bounds")
        bounds = [alpha_interval, (-correction_bound, correction_bound)]
        midpoint = np.asarray([0.5 * sum(alpha_interval), 0.0])
    rng = np.random.default_rng(seed)
    starts = [midpoint]
    while len(starts) < n_starts:
        starts.append(np.asarray([rng.uniform(*bound) for bound in bounds]))

    best = np.inf
    best_values = None
    optimizer_values = []
    for start in starts:
        result = minimize(
            lambda values: evaluate(values)[0],
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-8},
        )
        value = float(result.fun)
        optimizer_values.append(value)
        if value < best:
            best = value
            best_values = np.asarray(result.x)
    assert best_values is not None
    alpha_hat, correction_hat, omega_hat = unpack(best_values)
    nll, amplitude_hat = evaluate(best_values)
    return ProfileMLE(
        alpha=alpha_hat,
        log_amplitude=amplitude_hat,
        correction=correction_hat,
        omega=omega_hat,
        negative_log_likelihood=nll,
        optimizer_values=tuple(optimizer_values),
    )


def local_whittle(
    modes_by_size: Mapping[int, ArrayLike],
    *,
    design: Sequence[int | float] = DESIGN,
    low_frequency_fraction: float = 0.25,
    alpha_interval: tuple[float, float] = (0.35, 0.65),
) -> LocalWhittleEstimate:
    """Gaussian local Whittle estimate using the lowest observed frequencies.

    Periodograms use the continuum normalization ``|c_k|^2/L``. A single
    amplitude is profiled for every candidate exponent. The bandwidth is a
    declared fraction of the pooled positive-frequency observations.
    """

    if not 0.0 < low_frequency_fraction <= 1.0:
        raise ValueError("low_frequency_fraction must lie in (0,1]")
    observations = _validated_modes(modes_by_size, design)
    frequencies = []
    powers = []
    for L_value in design:
        L = int(L_value)
        _, k = k_grid(L)
        sample_power = np.abs(observations[L]) ** 2 / L
        frequencies.append(np.tile(k, sample_power.shape[0]))
        powers.append(sample_power.ravel())
    frequency = np.concatenate(frequencies)
    periodogram = np.concatenate(powers)
    cutoff = float(np.quantile(frequency, low_frequency_fraction))
    selected = frequency <= cutoff
    k = frequency[selected]
    values = periodogram[selected]
    log_k_mean = float(np.mean(np.log(k)))

    def objective(z_array: np.ndarray) -> float:
        z = float(z_array[0])
        profiled_amplitude = float(np.mean(values * k**z))
        return float(np.log(profiled_amplitude) - z * log_k_mean)

    z_bounds = (1.0 + 2.0 * alpha_interval[0], 1.0 + 2.0 * alpha_interval[1])
    result = minimize(
        objective,
        np.asarray([0.5 * sum(z_bounds)]),
        method="L-BFGS-B",
        bounds=[z_bounds],
        options={"ftol": 1e-14, "gtol": 1e-10},
    )
    z_hat = float(result.x[0])
    amplitude_hat = float(np.mean(values * k**z_hat))
    return LocalWhittleEstimate(
        alpha=(z_hat - 1.0) / 2.0,
        z=z_hat,
        profiled_log_amplitude=float(np.log(amplitude_hat)),
        objective=float(result.fun),
        mode_count=int(k.size),
        maximum_wavenumber=cutoff,
    )


def efficient_one_step(
    modes_by_size: Mapping[int, ArrayLike],
    *,
    center: LogCorrectionParameters,
    design: Sequence[int | float] = DESIGN,
) -> EfficientOneStepEstimate:
    """Oracle one-step alpha estimate using the exact efficient score.

    Omega is fixed by the task. Nuisances are log amplitude and correction.
    The starting point must be externally supplied; this is an oracle/local
    baseline, not a globally usable estimator by itself.
    """

    observations = _validated_modes(modes_by_size, design)
    replicate_count = next(iter(observations.values())).shape[0]
    fisher = fisher_information_design(design, center)[:3, :3]
    information = effective_information(fisher, target=0, nuisances=(1, 2))
    coefficients = efficient_score_coefficients(
        fisher, target=0, nuisances=(1, 2)
    )
    k_ref = reference_wavenumber(design)
    score_sum = np.zeros(3)
    for L_value in design:
        L = int(L_value)
        scores = score_modes(
            observations[L], L, center, k_ref=k_ref
        )[:, :3]
        score_sum += scores.sum(axis=0)
    efficient_score_sum = float(score_sum @ coefficients)
    update = efficient_score_sum / (replicate_count * information)
    return EfficientOneStepEstimate(
        alpha=center.alpha + update,
        center_alpha=center.alpha,
        efficient_information_per_replicate=information,
        replicate_count=replicate_count,
        standardized_update=float(update * np.sqrt(replicate_count * information)),
    )


def local_polynomial_log_periodogram(
    modes_by_size: Mapping[int, ArrayLike],
    *,
    omega: float,
    design: Sequence[int | float] = DESIGN,
    low_frequency_fraction: float = 0.25,
) -> LogPeriodogramEstimate:
    """Bias-reduced log-periodogram regression with a fixed correction basis.

    The regression basis is ``[1, log(k), (k/k_ref)**omega]``. This is the
    finite-design analogue of a local-polynomial long-memory correction and
    is labeled log-periodogram rather than exact local Whittle.
    """

    if omega <= 0.0:
        raise ValueError("omega must be positive")
    if not 0.0 < low_frequency_fraction <= 1.0:
        raise ValueError("low_frequency_fraction must lie in (0,1]")
    observations = _validated_modes(modes_by_size, design)
    k_ref = reference_wavenumber(design)
    frequencies = []
    log_powers = []
    for L_value in design:
        L = int(L_value)
        _, k = k_grid(L)
        power = np.abs(observations[L]) ** 2 / L
        frequencies.append(np.tile(k, power.shape[0]))
        log_powers.append(np.log(np.maximum(power.ravel(), np.finfo(float).tiny)))
    frequency = np.concatenate(frequencies)
    response = np.concatenate(log_powers)
    cutoff = float(np.quantile(frequency, low_frequency_fraction))
    selected = frequency <= cutoff
    k = frequency[selected]
    design_matrix = np.column_stack(
        (
            np.ones(k.size),
            np.log(k),
            (k / k_ref) ** omega,
        )
    )
    coefficients = np.linalg.lstsq(design_matrix, response[selected], rcond=None)[0]
    z = float(-coefficients[1])
    return LogPeriodogramEstimate(
        alpha=(z - 1.0) / 2.0,
        z=z,
        correction_coefficient=float(coefficients[2]),
        intercept=float(coefficients[0]),
        mode_count=int(k.size),
        maximum_wavenumber=cutoff,
    )
