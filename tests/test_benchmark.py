"""Public API gates for benchmark tasks and result records."""

import numpy as np
import pytest

from certinv.benchmark import BenchmarkTask, MetricRecord, ParameterPoint, standard_tasks


def test_standard_task_grid_is_frozen_and_unique() -> None:
    tasks = standard_tasks()
    assert len(tasks) == 25
    assert len({task.name for task in tasks}) == 25
    assert sum(task.stress_test for task in tasks) == 5


def test_task_sampling_and_geometry_share_one_parameterization() -> None:
    task = BenchmarkTask("smoke", omega=1.0, correction_bound=0.5)
    point = ParameterPoint(alpha=0.5, log_amplitude=0.1, correction=0.2)
    batch = task.sample(point, n=2_000, seed=44)
    assert batch.log_widths().shape == (2_000, 7)
    fisher = task.fisher(point)
    assert fisher.shape == (3, 3)
    assert task.effective_information(point) > 0.0
    assert task.raw_kl(point, point) == pytest.approx(0.0, abs=1e-12)


def test_task_rejects_out_of_class_points() -> None:
    task = BenchmarkTask("smoke", omega=1.0, correction_bound=0.1)
    with pytest.raises(ValueError, match="correction"):
        task.sample(
            ParameterPoint(alpha=0.5, log_amplitude=0.0, correction=0.2),
            n=2,
            seed=1,
        )


def test_metric_record_keeps_ledgers_explicit() -> None:
    record = MetricRecord(
        task_name="fixed-omega-1-B-0.5",
        model_name="profile-mle",
        ledger="minimax_risk",
        metric="rmse",
        mean=0.02,
        sem=0.001,
        seeds=(1, 2, 3, 4, 5),
        certificate_status="estimated",
    )
    assert record.to_dict()["ledger"] == "minimax_risk"
