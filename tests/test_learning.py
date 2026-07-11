"""Gates for simulation streams and representation/estimator separation."""

import numpy as np

from certinv.benchmark import BenchmarkTask, ParameterPoint
from certinv.learning import (
    build_raw_system,
    build_spectral_power_system,
    build_summary_system,
    frozen_representations,
    sample_learning_batch,
    sample_parameter_batch,
    spectral_score_weight_matrix,
)
from certinv.structured import reference_wavenumber, sample_modes, spectrum
from certinv.testbed import field_from_modes, k_grid


def test_parameter_prior_is_independent_and_inside_task() -> None:
    task = BenchmarkTask("train", omega=1.0, correction_bound=0.5)
    parameters = sample_parameter_batch(task, 30_000, np.random.default_rng(7))
    correlations = np.corrcoef(parameters.matrix(), rowvar=False)
    assert np.max(np.abs(correlations - np.eye(3))) < 0.025
    assert np.max(np.abs(parameters.correction)) <= 0.5


def test_summary_system_exposes_frozen_bottleneck() -> None:
    task = BenchmarkTask("train", omega=1.0, correction_bound=0.25)
    batch = sample_learning_batch(task, 32, np.random.default_rng(8), want_fields=False)
    model = build_summary_system(bottleneck_dim=3, seed=1)
    representation = frozen_representations(model, batch)
    assert representation.shape == (32, 3)


def test_raw_system_exposes_frozen_bottleneck() -> None:
    task = BenchmarkTask("train", omega=1.0, correction_bound=0.25)
    batch = sample_learning_batch(task, 8, np.random.default_rng(9), want_fields=True)
    model = build_raw_system(task.design, bottleneck_dim=3, seed=1)
    representation = frozen_representations(model, batch)
    assert representation.shape == (8, 3)


def test_spectral_power_features_match_centered_mode_power() -> None:
    import torch

    task = BenchmarkTask("spectral", omega=1.0, correction_bound=0.25)
    point = ParameterPoint(0.5, 0.0, 0.1)
    model = build_spectral_power_system(
        task, point, bottleneck_dim=3, output_dim=3, seed=2
    )
    rng = np.random.default_rng(5)
    params = point.to_model(omega=task.omega)
    k_ref = reference_wavenumber(task.design)
    fields = []
    expected = []
    for L in task.design:
        modes = sample_modes(L, params, rng, k_ref=k_ref, n=4)
        fields.append(torch.from_numpy(field_from_modes(modes, L).astype(np.float32)))
        _, k = k_grid(L)
        variance = int(L) * spectrum(k, params, k_ref=k_ref)
        expected.append(np.abs(modes) ** 2 / variance - 1.0)
    actual = model.power_features(tuple(fields)).detach().numpy()
    np.testing.assert_allclose(
        actual, np.column_stack(expected), rtol=2e-5, atol=2e-5
    )


def test_whitened_spectral_score_operator_has_identity_information() -> None:
    task = BenchmarkTask("spectral", omega=1.0, correction_bound=0.25)
    point = ParameterPoint(0.5, 0.0, 0.1)
    weights = spectral_score_weight_matrix(task, point)
    assert weights.shape[1] == 3
    np.testing.assert_allclose(weights.T @ weights, np.eye(3), atol=2e-12)
