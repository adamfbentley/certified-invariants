"""Sanity gates for the explicitly approximate summary surrogate."""

import numpy as np

from certinv.baselines import DESIGN
from certinv.structured import LogCorrectionParameters, reference_wavenumber, sample_modes
from certinv.summary_surrogate import matched_logwidth_normal, width_moments


def test_width_moments_match_monte_carlo() -> None:
    params = LogCorrectionParameters(alpha=0.5, correction=0.3, omega=1.0)
    k_ref = reference_wavenumber(DESIGN)
    rng = np.random.default_rng(700)
    modes = sample_modes(64, params, rng, k_ref=k_ref, n=100_000)
    widths = 2.0 * np.sum(np.abs(modes) ** 2, axis=1) / 64**2
    mean, variance = width_moments(64, params, k_ref=k_ref)
    assert abs(widths.mean() / mean - 1.0) < 0.01
    assert abs(widths.var() / variance - 1.0) < 0.03


def test_matched_logwidth_parameters_define_positive_variance() -> None:
    params = LogCorrectionParameters(alpha=0.4, correction=-0.5, omega=2.0)
    mean, variance = matched_logwidth_normal(
        128, params, k_ref=reference_wavenumber(DESIGN)
    )
    assert np.isfinite(mean)
    assert variance > 0.0
