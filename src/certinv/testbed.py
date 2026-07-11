"""Clean fractional-EW Gaussian sequence testbed.

The physical spectrum inherited from experiment 81 is

    S(k) = D / (nu k**z + nu2 k**(z + omega)),  z = 1 + 2 alpha.

Only the ratios ``D / nu`` and ``nu2 / nu`` are identifiable from the
spectrum.  New code therefore uses the explicit chart

    (alpha, log_amplitude=log(D/nu), correction_ratio=nu2/nu, omega).

In this chart the correction is proportional to ``k**(+omega)`` and
vanishes in the infrared.  The alpha score below holds ``omega`` fixed.
The legacy implementation used a different alpha direction in some Fisher
calculations: it held the absolute correction exponent ``z + omega`` fixed.
Both directions are exposed by :func:`alpha_log_spectral_gradient`, but all
matrix-valued information APIs use the declared chart above.

``legacy/`` remains provenance-frozen.  :func:`load_legacy` exists only for
reproduction checks and must not be used by new scientific experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import pathlib
import sys
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray


PARAMETER_NAMES = ("alpha", "log_amplitude", "correction_ratio", "omega")
_LEGACY = pathlib.Path(__file__).resolve().parents[2] / "legacy" / "testbed_source.py"


@dataclass(frozen=True)
class SpectralParameters:
    """Parameters of the identifiable spectral chart.

    ``correction_ratio`` may be negative only when the denominator remains
    positive on every observed mode.  Positivity is checked whenever a
    spectrum is evaluated.  ``omega`` is deliberately required to be
    positive so the correction is infrared-irrelevant.
    """

    alpha: float
    log_amplitude: float = 0.0
    correction_ratio: float = 0.0
    omega: float = 1.0

    def __post_init__(self) -> None:
        values = np.asarray(
            [self.alpha, self.log_amplitude, self.correction_ratio, self.omega],
            dtype=float,
        )
        if not np.all(np.isfinite(values)):
            raise ValueError("all spectral parameters must be finite")
        if self.omega <= 0.0:
            raise ValueError("omega must be positive for an irrelevant correction")

    @property
    def z(self) -> float:
        return 1.0 + 2.0 * self.alpha


def from_legacy_parameters(
    z: float,
    D: float,
    nu: float,
    nu2: float,
    omega: float,
) -> SpectralParameters:
    """Convert the redundant legacy chart without changing its spectrum."""

    if D <= 0.0 or nu <= 0.0:
        raise ValueError("D and nu must be positive")
    return SpectralParameters(
        alpha=(z - 1.0) / 2.0,
        log_amplitude=float(np.log(D / nu)),
        correction_ratio=nu2 / nu,
        omega=omega,
    )


def k_grid(L: int | float) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Return legacy-compatible positive modes, dropping DC and Nyquist."""

    L_int = int(L)
    if float(L_int) != float(L) or L_int < 4 or L_int % 2:
        raise ValueError("L must be an even integer >= 4")
    indices = np.arange(1, L_int // 2, dtype=np.int64)
    return indices, 2.0 * np.pi * indices / L_int


def _positive_denominator(
    k: ArrayLike, params: SpectralParameters
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    k_array = np.asarray(k, dtype=float)
    if k_array.ndim != 1 or k_array.size == 0 or np.any(k_array <= 0.0):
        raise ValueError("k must be a non-empty one-dimensional positive array")
    correction = params.correction_ratio * np.power(k_array, params.omega)
    denominator = 1.0 + correction
    if np.any(denominator <= 0.0):
        raise ValueError("correction makes the spectrum non-positive on this grid")
    return k_array, denominator


def spectrum(k: ArrayLike, params: SpectralParameters) -> NDArray[np.float64]:
    """Evaluate the exact continuum-normalized spectral density."""

    k_array, denominator = _positive_denominator(k, params)
    return (
        np.exp(params.log_amplitude)
        * np.power(k_array, -params.z)
        / denominator
    )


def log_spectral_gradients(
    k: ArrayLike, params: SpectralParameters
) -> NDArray[np.float64]:
    """Return ``d log S / d theta`` in ``PARAMETER_NAMES`` order.

    Alpha is differentiated at fixed ``(log_amplitude, correction_ratio,
    omega)``.  These per-mode gradients are the rows whose Gram matrix is
    the Fisher information for independent complex Gaussian modes.
    """

    k_array, denominator = _positive_denominator(k, params)
    log_k = np.log(k_array)
    k_omega = np.power(k_array, params.omega)
    ratio_over_denominator = params.correction_ratio * k_omega / denominator
    return np.column_stack(
        (
            -2.0 * log_k,
            np.ones_like(k_array),
            -k_omega / denominator,
            -ratio_over_denominator * log_k,
        )
    )


def alpha_log_spectral_gradient(
    k: ArrayLike,
    params: SpectralParameters,
    *,
    chart: str = "fixed_omega",
) -> NDArray[np.float64]:
    """Return the alpha direction under an explicitly named chart.

    ``fixed_omega`` is the derivative in the declared clean chart.
    ``fixed_absolute_correction_exponent`` reproduces the legacy direction
    where ``z + omega`` is held fixed as alpha varies.
    """

    gradients = log_spectral_gradients(k, params)
    if chart == "fixed_omega":
        return gradients[:, 0]
    if chart == "fixed_absolute_correction_exponent":
        # beta = z + omega fixed => d omega / d alpha = -2.
        return gradients[:, 0] - 2.0 * gradients[:, 3]
    raise ValueError(
        "chart must be 'fixed_omega' or "
        "'fixed_absolute_correction_exponent'"
    )


def fisher_information(L: int | float, params: SpectralParameters) -> NDArray[np.float64]:
    """Exact full-data Fisher matrix for one field of size ``L``."""

    _, k = k_grid(L)
    gradients = log_spectral_gradients(k, params)
    return gradients.T @ gradients


def fisher_information_design(
    design: Iterable[int | float], params: SpectralParameters
) -> NDArray[np.float64]:
    """Exact Fisher matrix for independent fields at all design sizes."""

    total = np.zeros((len(PARAMETER_NAMES), len(PARAMETER_NAMES)), dtype=float)
    for L in design:
        total += fisher_information(L, params)
    return total


def score_modes(
    modes: ArrayLike, L: int | float, params: SpectralParameters
) -> NDArray[np.float64]:
    """Exact likelihood score of one or more complex-mode observations.

    ``modes`` may have shape ``(n_modes,)`` or ``(n_samples, n_modes)``.
    The result has shape ``(4,)`` or ``(n_samples, 4)`` respectively.
    """

    _, k = k_grid(L)
    mode_array = np.asarray(modes)
    if mode_array.shape[-1] != k.size:
        raise ValueError(f"expected {k.size} modes, got {mode_array.shape[-1]}")
    variance = int(L) * spectrum(k, params)
    centered_power = np.abs(mode_array) ** 2 / variance - 1.0
    return centered_power @ log_spectral_gradients(k, params)


def sample_modes(
    L: int | float,
    params: SpectralParameters,
    rng: np.random.Generator,
    *,
    n: int | None = None,
) -> NDArray[np.complex128]:
    """Sample the independent complex Fourier modes."""

    if n is not None and n <= 0:
        raise ValueError("n must be positive")
    _, k = k_grid(L)
    variance = int(L) * spectrum(k, params)
    shape = variance.shape if n is None else (n, variance.size)
    scale = np.sqrt(variance / 2.0)
    real = rng.normal(size=shape) * scale
    imag = rng.normal(size=shape) * scale
    return real + 1j * imag


def field_from_modes(modes: ArrayLike, L: int | float) -> NDArray[np.float64]:
    """Transform one or more positive-frequency mode arrays to real fields."""

    L_int = int(L)
    _, k = k_grid(L_int)
    mode_array = np.asarray(modes)
    if mode_array.shape[-1] != k.size:
        raise ValueError(f"expected {k.size} modes, got {mode_array.shape[-1]}")
    fft_shape = mode_array.shape[:-1] + (L_int // 2 + 1,)
    coefficients = np.zeros(fft_shape, dtype=complex)
    coefficients[..., 1 : k.size + 1] = mode_array
    return np.fft.irfft(coefficients, n=L_int, axis=-1)


def sample_fields(
    L: int | float,
    params: SpectralParameters,
    n: int,
    seed: int,
) -> NDArray[np.float64]:
    """Sample ``n`` independent real fields with a local RNG."""

    rng = np.random.default_rng(seed)
    return field_from_modes(sample_modes(L, params, rng, n=n), L)


def exact_width_squared(L: int | float, params: SpectralParameters) -> float:
    """Exact finite-mode expectation of the spatial mean-square width."""

    L_int = int(L)
    _, k = k_grid(L_int)
    return float(2.0 * np.sum(spectrum(k, params)) / L_int)


def kl_divergence_modes(
    L: int | float,
    first: SpectralParameters,
    second: SpectralParameters,
) -> float:
    """Exact ``KL(P_first || P_second)`` for one field's complex modes."""

    _, k = k_grid(L)
    first_spectrum = spectrum(k, first)
    second_spectrum = spectrum(k, second)
    ratio = first_spectrum / second_spectrum
    return float(np.sum(ratio - 1.0 - np.log(ratio)))


def kl_divergence_design(
    design: Iterable[int | float],
    first: SpectralParameters,
    second: SpectralParameters,
) -> float:
    """Exact KL for independent fields across a design ladder."""

    return float(sum(kl_divergence_modes(L, first, second) for L in design))


def load_legacy():
    """Load the frozen parent script for reproduction checks only."""

    spec = importlib.util.spec_from_file_location("certinv_legacy_testbed", _LEGACY)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load legacy testbed from {_LEGACY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["certinv_legacy_testbed"] = module
    spec.loader.exec_module(module)
    return module
