"""Smoke gates for separate Bayes and minimax training ledgers."""

from certinv.benchmark import BenchmarkTask
from certinv.training import (
    evaluate_summary_risk,
    parameter_grid,
    train_summary_bayes,
    train_summary_group_dro,
    train_summary_minimax,
    train_summary_smooth_max,
    train_summary_score,
    train_raw_score,
    train_shared_spectral_power_score,
)


def test_parameter_grid_covers_declared_corners() -> None:
    task = BenchmarkTask("grid", omega=1.0, correction_bound=0.5)
    grid = parameter_grid(task, 3)
    assert len(grid) == 27
    assert min(point.alpha for point in grid) == task.alpha_interval[0]
    assert max(point.correction for point in grid) == task.correction_bound


def test_bayes_and_minimax_trainers_have_distinct_traces() -> None:
    task = BenchmarkTask("smoke", omega=1.0, correction_bound=0.1)
    bayes, bayes_trace = train_summary_bayes(
        task, bottleneck_dim=1, n_steps=3, batch_size=16, seed=1
    )
    minimax, minimax_trace = train_summary_minimax(
        task,
        bottleneck_dim=1,
        n_steps=3,
        samples_per_cell=2,
        seed=1,
    )
    assert bayes_trace.regime == "bayes"
    assert minimax_trace.regime == "minimax"
    assert all(cell is not None for cell in minimax_trace.worst_cells)
    evaluation = evaluate_summary_risk(
        minimax, task, grid_density=2, n_per_cell=8, seed=99
    )
    assert evaluation.worst_risk >= evaluation.mean_risk


def test_group_dro_updates_a_normalized_adversary() -> None:
    task = BenchmarkTask("smoke", omega=1.0, correction_bound=0.1)
    _, trace, weights = train_summary_group_dro(
        task,
        bottleneck_dim=1,
        n_steps=4,
        samples_per_cell=2,
        seed=3,
    )
    assert trace.regime == "group_dro"
    assert abs(weights.sum() - 1.0) < 1e-10
    assert min(weights) > 0.0


def test_smooth_max_has_a_distinct_trace() -> None:
    task = BenchmarkTask("smoke", omega=1.0, correction_bound=0.1)
    _, trace = train_summary_smooth_max(
        task,
        bottleneck_dim=1,
        n_steps=3,
        samples_per_cell=2,
        seed=4,
        temperature=0.005,
    )
    assert trace.regime == "smooth_max"


def test_score_training_targets_a_regular_local_experiment() -> None:
    task = BenchmarkTask("score", omega=1.0, correction_bound=0.25)
    point = __import__("certinv.benchmark", fromlist=["ParameterPoint"]).ParameterPoint(
        0.5, 0.0, 0.1
    )
    model, trace = train_summary_score(
        task,
        point,
        bottleneck_dim=3,
        n_steps=3,
        batch_size=16,
        seed=5,
    )
    assert trace.regime == "score"
    assert model.head[-1].out_features == 3


def test_raw_score_training_has_vector_head() -> None:
    task = BenchmarkTask("score", omega=1.0, correction_bound=0.25)
    point = __import__("certinv.benchmark", fromlist=["ParameterPoint"]).ParameterPoint(
        0.5, 0.0, 0.1
    )
    model, trace = train_raw_score(
        task,
        point,
        bottleneck_dim=3,
        n_steps=1,
        batch_size=2,
        seed=6,
    )
    assert trace.regime == "raw_score"
    assert model.head[-1].out_features == 3


def test_shared_spectral_training_uses_one_head_per_point() -> None:
    from certinv.benchmark import ParameterPoint

    task = BenchmarkTask("shared", omega=1.0, correction_bound=0.25)
    reference = ParameterPoint(0.5, 0.0, 0.0)
    points = (
        ParameterPoint(0.5, 0.0, -0.25),
        ParameterPoint(0.5, 0.0, 0.25),
    )
    model, trace = train_shared_spectral_power_score(
        task,
        reference,
        points,
        bottleneck_dim=3,
        n_steps=1,
        batch_size_per_point=2,
        seed=7,
    )
    assert trace.regime == "shared_spectral_score"
    assert len(model.heads) == len(points)
