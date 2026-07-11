"""Independent gates for the positive log-spectrum ambiguity candidate."""

from dataclasses import replace

import numpy as np

from certinv.baselines import DESIGN
from certinv.structured import (
    LogCorrectionParameters,
    fisher_information_design,
    kl_divergence_design,
    log_spectral_gradients,
    reference_wavenumber,
    spectrum,
)
from certinv.testbed import k_grid


def test_correction_is_bounded_positive_and_ir_irrelevant() -> None:
    k_ref = reference_wavenumber(DESIGN)
    k = np.asarray([1e-8, 1e-4, 0.1, k_ref])
    leading = spectrum(k, LogCorrectionParameters(alpha=0.5), k_ref=k_ref)
    for coefficient in (-4.0, 4.0):
        params = LogCorrectionParameters(
            alpha=0.5, correction=coefficient, omega=0.7
        )
        corrected = spectrum(k, params, k_ref=k_ref)
        assert np.all(corrected > 0.0)
        log_distortion = np.log(corrected / leading)
        assert np.max(np.abs(log_distortion)) <= abs(coefficient) + 1e-12
        assert abs(log_distortion[0]) < abs(log_distortion[1])


def test_structured_gradients_match_finite_differences() -> None:
    params = LogCorrectionParameters(
        alpha=0.45, log_amplitude=0.2, correction=-0.3, omega=0.8
    )
    k_ref = reference_wavenumber(DESIGN)
    _, k = k_grid(64)
    gradients = log_spectral_gradients(k, params, k_ref=k_ref)
    fields = ("alpha", "log_amplitude", "correction", "omega")
    step = 1e-6
    for column, field in enumerate(fields):
        plus = replace(params, **{field: getattr(params, field) + step})
        minus = replace(params, **{field: getattr(params, field) - step})
        finite = (
            np.log(spectrum(k, plus, k_ref=k_ref))
            - np.log(spectrum(k, minus, k_ref=k_ref))
        ) / (2.0 * step)
        np.testing.assert_allclose(finite, gradients[:, column], rtol=2e-7, atol=2e-9)


def test_kl_hessian_matches_fisher() -> None:
    params = LogCorrectionParameters(
        alpha=0.5, log_amplitude=0.1, correction=0.2, omega=1.0
    )
    fisher = fisher_information_design(DESIGN, params)
    direction = np.asarray([0.3, -0.2, 0.4, 0.1])
    step = 1e-4
    shifted = LogCorrectionParameters(
        alpha=params.alpha + step * direction[0],
        log_amplitude=params.log_amplitude + step * direction[1],
        correction=params.correction + step * direction[2],
        omega=params.omega + step * direction[3],
    )
    kl = kl_divergence_design(DESIGN, params, shifted)
    expected = 0.5 * step**2 * direction @ fisher @ direction
    np.testing.assert_allclose(kl, expected, rtol=2e-3, atol=1e-10)
