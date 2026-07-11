"""Calibration gates for simulation-based summary KL validation."""

import numpy as np
import pytest

from certinv.summary_validation import knn_kl_divergence


def test_knn_kl_is_near_zero_for_equal_gaussians() -> None:
    first = np.random.default_rng(1).normal(size=(15_000, 3))
    second = np.random.default_rng(2).normal(size=(15_000, 3))
    estimate = knn_kl_divergence(first, second, neighbors=8)
    assert abs(estimate) < 0.06


def test_knn_kl_recovers_gaussian_location_shift() -> None:
    shift = np.asarray([0.35, -0.2])
    first = np.random.default_rng(3).normal(size=(25_000, 2))
    second = np.random.default_rng(4).normal(size=(25_000, 2)) + shift
    truth = 0.5 * float(shift @ shift)
    estimate = knn_kl_divergence(first, second, neighbors=8)
    assert estimate == pytest.approx(truth, abs=0.035)
