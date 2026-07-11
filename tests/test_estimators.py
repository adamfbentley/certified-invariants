"""Recovery gates for classical oracle baselines."""

import pytest

from certinv.baselines import DESIGN
from certinv.estimators import (
    efficient_one_step,
    local_polynomial_log_periodogram,
    local_whittle,
    profile_mle,
)
from certinv.structured import LogCorrectionParameters, reference_wavenumber, sample_modes


def test_profile_mle_recovers_fixed_omega_parameters() -> None:
    truth = LogCorrectionParameters(
        alpha=0.46, log_amplitude=0.25, correction=0.18, omega=1.0
    )
    k_ref = reference_wavenumber(DESIGN)
    modes = {
        int(L): sample_modes(
            L,
            truth,
            __import__("numpy").random.default_rng(1000 + int(L)),
            k_ref=k_ref,
            n=80,
        )
        for L in DESIGN
    }
    estimate = profile_mle(
        modes, correction_bound=0.5, omega=1.0, n_starts=6, seed=2
    )
    assert estimate.alpha == pytest.approx(truth.alpha, abs=0.01)
    assert estimate.log_amplitude == pytest.approx(truth.log_amplitude, abs=0.04)
    assert estimate.correction == pytest.approx(truth.correction, abs=0.05)


def test_local_whittle_recovers_benign_exponent() -> None:
    truth = LogCorrectionParameters(alpha=0.43, log_amplitude=-0.1, omega=1.0)
    k_ref = reference_wavenumber(DESIGN)
    modes = {
        int(L): sample_modes(
            L,
            truth,
            __import__("numpy").random.default_rng(2000 + int(L)),
            k_ref=k_ref,
            n=120,
        )
        for L in DESIGN
    }
    estimate = local_whittle(modes, low_frequency_fraction=0.25)
    assert estimate.alpha == pytest.approx(truth.alpha, abs=0.015)


def test_efficient_one_step_is_locally_centered_and_scaled() -> None:
    truth = LogCorrectionParameters(
        alpha=0.5, log_amplitude=0.1, correction=0.2, omega=1.0
    )
    k_ref = reference_wavenumber(DESIGN)
    modes = {
        int(L): sample_modes(
            L,
            truth,
            __import__("numpy").random.default_rng(3000 + int(L)),
            k_ref=k_ref,
            n=500,
        )
        for L in DESIGN
    }
    estimate = efficient_one_step(modes, center=truth)
    assert estimate.alpha == pytest.approx(truth.alpha, abs=0.01)
    assert abs(estimate.standardized_update) < 3.0


def test_local_polynomial_regression_absorbs_declared_correction() -> None:
    truth = LogCorrectionParameters(
        alpha=0.44, log_amplitude=0.0, correction=0.4, omega=1.0
    )
    k_ref = reference_wavenumber(DESIGN)
    modes = {
        int(L): sample_modes(
            L,
            truth,
            __import__("numpy").random.default_rng(4000 + int(L)),
            k_ref=k_ref,
            n=300,
        )
        for L in DESIGN
    }
    estimate = local_polynomial_log_periodogram(
        modes, omega=1.0, low_frequency_fraction=0.5
    )
    assert estimate.alpha == pytest.approx(truth.alpha, abs=0.015)
    assert estimate.correction_coefficient == pytest.approx(
        truth.correction, abs=0.06
    )
