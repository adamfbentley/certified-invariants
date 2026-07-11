"""Independent gates for the Stage-0 coherence phase."""

from dataclasses import replace

import numpy as np
import pytest

from certinv.information import (
    cross_fitted_linear_conditional_scores,
    effective_information,
    induced_fisher_cross_moment,
    information_certificate,
    replicated_cross_moment_summary,
    variational_information_lower_bound,
)
from certinv.testbed import (
    SpectralParameters,
    alpha_log_spectral_gradient,
    fisher_information,
    from_legacy_parameters,
    k_grid,
    log_spectral_gradients,
    sample_modes,
    score_modes,
    spectrum,
)


def test_clean_spectrum_matches_legacy_formula() -> None:
    z, D, nu, nu2, omega = 2.1, 3.0, 1.7, 0.4, 0.8
    params = from_legacy_parameters(z, D, nu, nu2, omega)
    _, k = k_grid(64)
    expected = D / (nu * k**z + nu2 * k ** (z + omega))
    np.testing.assert_allclose(spectrum(k, params), expected, rtol=2e-15, atol=0.0)


def test_correction_is_ir_irrelevant_k_to_positive_omega() -> None:
    params = SpectralParameters(alpha=0.5, correction_ratio=0.5, omega=1.0)
    k = np.asarray([1e-6, 1e-3, 1e-1])
    leading = np.exp(params.log_amplitude) * k ** (-params.z)
    relative = spectrum(k, params) / leading
    assert abs(relative[0] - 1.0) < abs(relative[1] - 1.0)
    assert abs(relative[1] - 1.0) < abs(relative[2] - 1.0)


@pytest.mark.parametrize("column", range(4))
def test_log_spectral_gradients_match_fixed_coordinate_finite_differences(
    column: int,
) -> None:
    params = SpectralParameters(
        alpha=0.43,
        log_amplitude=0.2,
        correction_ratio=0.3,
        omega=0.7,
    )
    _, k = k_grid(96)
    step = 1e-6
    fields = ("alpha", "log_amplitude", "correction_ratio", "omega")
    plus = replace(params, **{fields[column]: getattr(params, fields[column]) + step})
    minus = replace(params, **{fields[column]: getattr(params, fields[column]) - step})
    finite_difference = (np.log(spectrum(k, plus)) - np.log(spectrum(k, minus))) / (
        2.0 * step
    )
    analytic = log_spectral_gradients(k, params)[:, column]
    np.testing.assert_allclose(finite_difference, analytic, rtol=2e-7, atol=2e-9)


def test_legacy_alpha_direction_is_an_explicit_chart_transform() -> None:
    params = SpectralParameters(alpha=0.5, correction_ratio=0.5, omega=1.0)
    _, k = k_grid(256)
    gradients = log_spectral_gradients(k, params)
    transformed = gradients[:, 0] - 2.0 * gradients[:, 3]
    legacy_closed_form = -2.0 * np.log(k) / (
        1.0 + params.correction_ratio * k**params.omega
    )
    np.testing.assert_allclose(
        alpha_log_spectral_gradient(
            k, params, chart="fixed_absolute_correction_exponent"
        ),
        transformed,
        rtol=2e-15,
        atol=0.0,
    )
    np.testing.assert_allclose(transformed, legacy_closed_form, rtol=2e-15, atol=0.0)


def test_effective_information_is_invariant_to_target_plus_nuisance_direction() -> None:
    params = SpectralParameters(alpha=0.5, correction_ratio=0.5, omega=1.0)
    _, k = k_grid(256)
    gradients = log_spectral_gradients(k, params)
    standard_fisher = gradients.T @ gradients
    standard = effective_information(
        standard_fisher, target=0, nuisances=(1, 2, 3)
    )

    transformed_gradients = gradients.copy()
    transformed_gradients[:, 0] -= 2.0 * gradients[:, 3]
    transformed_fisher = transformed_gradients.T @ transformed_gradients
    transformed = effective_information(
        transformed_fisher, target=0, nuisances=(1, 2, 3)
    )
    assert standard > 0.0
    np.testing.assert_allclose(transformed, standard, rtol=2e-10, atol=1e-10)


def test_free_omega_at_zero_correction_is_rejected_as_nonregular() -> None:
    params = SpectralParameters(alpha=0.5, correction_ratio=0.0, omega=1.0)
    fisher = fisher_information(128, params)
    with pytest.raises(ValueError, match="singular"):
        effective_information(fisher, target=0, nuisances=(1, 2, 3))
    # Fixing omega produces a regular nuisance block.
    assert effective_information(fisher, target=0, nuisances=(1, 2)) > 0.0


def test_score_covariance_matches_exact_fisher() -> None:
    params = SpectralParameters(
        alpha=0.47, log_amplitude=0.1, correction_ratio=0.2, omega=0.9
    )
    rng = np.random.default_rng(81)
    batches = 30
    per_batch = 5_000
    modes = sample_modes(32, params, rng, n=batches * per_batch)
    scores = score_modes(modes, 32, params)
    second_moments = np.asarray(
        [
            batch.T @ batch / per_batch
            for batch in np.split(scores, batches, axis=0)
        ]
    )
    empirical = second_moments.mean(axis=0)
    sem = second_moments.std(axis=0, ddof=1) / np.sqrt(batches)
    exact = fisher_information(32, params)
    assert np.all(np.abs(empirical - exact) < 4.0 * sem)


def test_cross_fitted_conditional_score_obeys_data_processing() -> None:
    rng = np.random.default_rng(20260711)
    n = 20_000
    observed = rng.normal(size=(n, 2))
    full_score = (observed[:, 0] + observed[:, 1])[:, None]
    representation = observed[:, :1]
    predictions = cross_fitted_linear_conditional_scores(
        representation, full_score, folds=5, seed=11
    )
    certificate = information_certificate(
        np.asarray([[2.0]]),
        predictions,
        target=0,
        relative_tolerance=0.03,
    )
    assert not certificate.data_processing_violation
    assert certificate.fraction == pytest.approx(0.5, abs=0.025)


def test_certificate_does_not_clip_a_leakage_violation() -> None:
    conditional_scores = np.tile(np.asarray([[-2.0], [2.0]]), (100, 1))
    certificate = information_certificate(
        np.asarray([[1.0]]), conditional_scores, target=0
    )
    assert certificate.fraction == pytest.approx(4.0)
    assert certificate.data_processing_violation


def test_cross_moment_and_variational_forms_are_unbiased_at_a_null() -> None:
    rng = np.random.default_rng(9)
    scores = rng.normal(size=(30_000, 1))
    null_representation = rng.normal(size=(30_000, 2))
    predictions = cross_fitted_linear_conditional_scores(
        null_representation, scores, folds=5, seed=3
    )
    cross = induced_fisher_cross_moment(predictions, scores)[0, 0]
    lower = variational_information_lower_bound(predictions, scores)[0, 0]
    assert abs(cross) < 0.01
    assert lower <= 0.01


def test_replicated_cross_moment_summary_reports_bootstrap_resolution() -> None:
    cross = np.repeat(np.diag([0.4, 0.3, 0.2])[None, :, :], 8, axis=0)
    prediction = cross.copy()
    summary = replicated_cross_moment_summary(
        cross,
        prediction,
        np.diag([2.0, 1.0, 1.0]),
        target=0,
        nuisances=(1, 2),
        bootstrap_draws=200,
        seed=14,
    )
    assert summary.replicate_count == 8
    assert summary.bootstrap_valid_fraction == 1.0
    assert summary.information_fraction == pytest.approx(0.2)
    assert summary.relative_matrix_disagreement == 0.0
    assert not summary.data_processing_violation
