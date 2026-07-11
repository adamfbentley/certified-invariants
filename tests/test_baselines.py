"""Fast deterministic gates for the historical baseline port."""

import pytest

from certinv.baselines import raw_local_rmse_scale, summary_local_rmse_scale


def test_historical_local_scales_reproduce_exactly() -> None:
    assert raw_local_rmse_scale() == pytest.approx(0.02726733265985759, rel=1e-12)
    assert summary_local_rmse_scale() == pytest.approx(
        0.04774441370065153, rel=1e-10
    )
