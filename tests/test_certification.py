"""Smoke gate for frozen learned-representation certification."""

import numpy as np
import pytest

from certinv.benchmark import BenchmarkTask, ParameterPoint
from certinv.certification import (
    analytic_linear_score_certificate,
    certify_score_arrays,
    certify_summary_representation,
)
from certinv.learning import build_summary_system


def test_untrained_frozen_representation_certificate_is_finite() -> None:
    task = BenchmarkTask("cert", omega=1.0, correction_bound=0.25)
    point = ParameterPoint(alpha=0.5, log_amplitude=0.0, correction=0.1)
    model = build_summary_system(bottleneck_dim=3, seed=2)
    certificate = certify_summary_representation(
        model, task, point, n=20_000, seed=90
    )
    assert certificate.full_effective_information > 0.0
    assert (
        certificate.induced_effective_information is None
        or certificate.induced_effective_information >= 0.0
    )
    assert certificate.prediction_effective_information >= 0.0
    assert not certificate.data_processing_violation


def test_exact_score_array_representation_is_near_the_ceiling() -> None:
    rng = np.random.default_rng(4)
    scores = rng.normal(size=(20_000, 3)) @ np.asarray(
        [[1.0, 0.2, 0.1], [0.0, 0.8, 0.1], [0.0, 0.0, 0.6]]
    )
    fisher = np.cov(scores, rowvar=False, bias=True)
    point = ParameterPoint(0.5, 0.0, 0.1)
    certificate = certify_score_arrays(
        scores, scores, fisher, point, omega=1.0, seed=31
    )
    assert certificate.information_fraction is not None
    assert abs(certificate.information_fraction - 1.0) < 0.005
    assert certificate.relative_matrix_disagreement < 0.005


def test_analytic_linear_certificate_is_exact_on_score_subspace() -> None:
    rng = np.random.default_rng(18)
    score_weight = rng.normal(size=(20, 3))
    certificate = analytic_linear_score_certificate(
        score_weight.T, score_weight
    )
    assert certificate.information_fraction_lower_bound == pytest.approx(1.0)
    assert certificate.representation_rank == 3
    assert certificate.minimum_residual_eigenvalue > -1e-10

    weighted = analytic_linear_score_certificate(
        score_weight.T,
        score_weight,
        feature_covariance=np.linspace(0.5, 1.5, score_weight.shape[0]),
    )
    assert weighted.information_fraction_lower_bound == pytest.approx(1.0)
    assert weighted.minimum_residual_eigenvalue > -1e-10
