"""Gates for physical validity of the correction-amplitude class."""

import numpy as np
import pytest

from certinv.ambiguity import (
    correction_ratio_from_u,
    correction_size,
    maximum_positive_correction,
    symmetric_u_limit,
)
from certinv.ceilings import local_ceiling, structured_local_ceiling
from certinv.structured import LogCorrectionParameters
from certinv.testbed import SpectralParameters


@pytest.mark.parametrize("u", (-0.75, -0.2, 0.0, 0.03))
def test_correction_coordinate_round_trip(u: float) -> None:
    solution = correction_ratio_from_u(u, alpha=0.5, omega=1.0)
    params = SpectralParameters(
        alpha=0.5, correction_ratio=solution.correction_ratio, omega=1.0
    )
    assert correction_size(params) == pytest.approx(u, abs=2e-9)
    assert solution.positive_spectrum_margin > 0.0


def test_unattainable_positive_u_is_rejected_not_saturated() -> None:
    maximum = maximum_positive_correction(alpha=0.5, omega=2.5)
    assert maximum < 0.1
    with pytest.raises(ValueError, match="infeasible"):
        correction_ratio_from_u(0.5, alpha=0.5, omega=2.5)


def test_legacy_symmetric_grid_is_not_physically_feasible() -> None:
    result = symmetric_u_limit(
        alpha_values=(0.35, 0.5, 0.65),
        omega_values=(0.3, 1.0, 2.5),
    )
    assert result["symmetric_u_limit"] < 0.1
    assert result["limiting_cell"]["omega"] == 2.5


def test_local_ceiling_reports_score_angle() -> None:
    ceiling = local_ceiling(
        SpectralParameters(alpha=0.5, correction_ratio=0.1, omega=1.0),
        nuisances=("log_amplitude", "correction_ratio", "omega"),
    )
    assert 0.0 < ceiling.effective_target_information < ceiling.raw_target_information
    assert ceiling.retained_fraction == pytest.approx(
        np.sin(np.radians(ceiling.principal_angle_degrees)) ** 2
    )


def test_structured_local_ceiling_matches_fixed_omega_task() -> None:
    params = LogCorrectionParameters(
        alpha=0.5, log_amplitude=0.0, correction=0.1, omega=0.5
    )
    ceiling = structured_local_ceiling(params)
    assert ceiling.parameter_names == ("alpha", "log_amplitude", "correction")
    assert ceiling.nuisance_names == ("log_amplitude", "correction")
    assert ceiling.effective_target_information > 0.0
    assert ceiling.retained_fraction == pytest.approx(
        np.sin(np.radians(ceiling.principal_angle_degrees)) ** 2
    )
    assert np.isfinite(ceiling.fisher_condition_number)
