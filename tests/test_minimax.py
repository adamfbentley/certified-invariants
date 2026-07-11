"""Gates for exact full-field Le Cam optimization."""

import numpy as np
import pytest

from certinv.baselines import DESIGN
from certinv.minimax import raw_confusion_gap, raw_le_cam_floor
from certinv.testbed import k_grid


def analytic_pure_power_gap(separation: float) -> float:
    k = np.concatenate([k_grid(L)[1] for L in DESIGN])
    base = 2.0 * separation * np.log(k)
    shift = -np.log(np.mean(np.exp(base)))
    ratio = shift + base
    return float(np.sum(np.exp(ratio) - 1.0 - ratio))


def test_zero_correction_gap_matches_profiled_closed_form() -> None:
    result = raw_confusion_gap(0.03, 0.0, n_starts=3)
    assert result.kl == pytest.approx(analytic_pure_power_gap(0.03), rel=1e-11)


def test_larger_class_cannot_increase_confusion_kl() -> None:
    narrow = raw_confusion_gap(0.04, 0.1, n_starts=12, seed=1)
    wide = raw_confusion_gap(0.04, 0.5, n_starts=12, seed=1)
    assert wide.kl <= narrow.kl + 1e-8


def test_floor_reports_risk_conversion_and_respects_alpha_span() -> None:
    floor = raw_le_cam_floor(0.0, n_starts=3, tolerance=1e-3)
    assert 0.0 < floor.separation <= 0.30
    assert floor.rmse_lower_bound == pytest.approx(floor.separation / 4.0)
    assert floor.mse_lower_bound == pytest.approx(floor.separation**2 / 16.0)
