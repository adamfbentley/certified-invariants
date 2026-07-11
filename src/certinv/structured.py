"""Positive, symmetric candidate ambiguity family for robust experiments.

The legacy rational correction cannot support the requested symmetric width
amplitudes without approaching or crossing a spectral pole.  This candidate
uses the first-order RG form directly in log spectrum:

    log S(k) = a0 - (1 + 2 alpha) log k + b (k / k_ref)**omega.

Here ``k_ref`` is the largest observed wavenumber in the declared design.
Therefore ``|b| <= B`` means the absolute log-spectral distortion is at most
``B`` throughout the observed band. The correction vanishes in the infrared,
allows both coefficient signs, and the spectrum is positive for all finite b.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .baselines import DESIGN
from .testbed import k_grid


PARAMETER_NAMES = ("alpha", "log_amplitude", "correction", "omega")


@dataclass(frozen=True)
class LogCorrectionParameters:
    alpha: float
    log_amplitude: float = 0.0
    correction: float = 0.0
    omega: float = 1.0

    def __post_init__(self) -> None:
        values = np.asarray(
            [self.alpha, self.log_amplitude, self.correction, self.omega]
        )
        if not np.all(np.isfinite(values)):
            raise ValueError("all parameters must be finite")
        if self.omega <= 0.0:
            raise ValueError("omega must be positive")

    @property
    def z(self) -> float:
        return 1.0 + 2.0 * self.alpha


def reference_wavenumber(design: Iterable[int | float] = DESIGN) -> float:
    maxima = []
    for L in design:
        _, k = k_grid(L)
        maxima.append(float(k.max()))
    if not maxima:
        raise ValueError("design must not be empty")
    return max(maxima)


def log_spectrum(
    k: ArrayLike,
    params: LogCorrectionParameters,
    *,
    k_ref: float,
) -> NDArray[np.float64]:
    k_array = np.asarray(k, dtype=float)
    if k_array.ndim != 1 or k_array.size == 0 or np.any(k_array <= 0.0):
        raise ValueError("k must be a non-empty positive vector")
    if k_ref <= 0.0 or np.any(k_array > k_ref * (1.0 + 1e-12)):
        raise ValueError("k_ref must be positive and cover the observed band")
    normalized = k_array / k_ref
    return (
        params.log_amplitude
        - params.z * np.log(k_array)
        + params.correction * normalized**params.omega
    )


def spectrum(
    k: ArrayLike,
    params: LogCorrectionParameters,
    *,
    k_ref: float,
) -> NDArray[np.float64]:
    values = log_spectrum(k, params, k_ref=k_ref)
    if np.any(values > 700.0) or np.any(values < -745.0):
        raise ValueError("log spectrum is outside safe floating-point range")
    return np.exp(values)


def log_spectral_gradients(
    k: ArrayLike,
    params: LogCorrectionParameters,
    *,
    k_ref: float,
) -> NDArray[np.float64]:
    k_array = np.asarray(k, dtype=float)
    # Reuse validation.
    log_spectrum(k_array, params, k_ref=k_ref)
    normalized = k_array / k_ref
    basis = normalized**params.omega
    return np.column_stack(
        (
            -2.0 * np.log(k_array),
            np.ones_like(k_array),
            basis,
            params.correction * basis * np.log(normalized),
        )
    )


def fisher_information_design(
    design: Sequence[int | float], params: LogCorrectionParameters
) -> NDArray[np.float64]:
    k_ref = reference_wavenumber(design)
    fisher = np.zeros((4, 4), dtype=float)
    for L in design:
        _, k = k_grid(L)
        gradients = log_spectral_gradients(k, params, k_ref=k_ref)
        fisher += gradients.T @ gradients
    return fisher


def kl_divergence_design(
    design: Sequence[int | float],
    first: LogCorrectionParameters,
    second: LogCorrectionParameters,
) -> float:
    """Exact KL between full complex-mode experiments."""

    k_ref = reference_wavenumber(design)
    total = 0.0
    for L in design:
        _, k = k_grid(L)
        log_ratio = log_spectrum(k, first, k_ref=k_ref) - log_spectrum(
            k, second, k_ref=k_ref
        )
        total += float(np.sum(np.exp(log_ratio) - 1.0 - log_ratio))
    return total


def sample_modes(
    L: int | float,
    params: LogCorrectionParameters,
    rng: np.random.Generator,
    *,
    k_ref: float,
    n: int,
) -> NDArray[np.complex128]:
    if n <= 0:
        raise ValueError("n must be positive")
    _, k = k_grid(L)
    variance = int(L) * spectrum(k, params, k_ref=k_ref)
    shape = (n, k.size)
    return (
        rng.normal(size=shape) + 1j * rng.normal(size=shape)
    ) * np.sqrt(variance / 2.0)


def score_modes(
    modes: ArrayLike,
    L: int | float,
    params: LogCorrectionParameters,
    *,
    k_ref: float,
) -> NDArray[np.float64]:
    _, k = k_grid(L)
    values = np.asarray(modes)
    if values.shape[-1] != k.size:
        raise ValueError("mode count does not match L")
    variance = int(L) * spectrum(k, params, k_ref=k_ref)
    centered_power = np.abs(values) ** 2 / variance - 1.0
    return centered_power @ log_spectral_gradients(k, params, k_ref=k_ref)


def exact_width_squared(
    L: int | float,
    params: LogCorrectionParameters,
    *,
    k_ref: float,
) -> float:
    _, k = k_grid(L)
    return float(2.0 * np.sum(spectrum(k, params, k_ref=k_ref)) / int(L))

