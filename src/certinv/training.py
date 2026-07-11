"""Bayes and strict grid-minimax training for benchmark systems."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np

from .benchmark import BenchmarkTask, ParameterPoint
from .learning import (
    ParameterBatch,
    build_summary_system,
    sample_learning_batch,
    sample_parameter_batch,
)


@dataclass(frozen=True)
class TrainingTrace:
    regime: Literal["bayes", "minimax", "group_dro", "smooth_max", "score", "raw_score", "spectral_score", "shared_spectral_score"]
    seed: int
    losses: tuple[float, ...]
    worst_cells: tuple[tuple[float, float, float] | None, ...]


@dataclass(frozen=True)
class RiskEvaluation:
    grid_density: int
    n_per_cell: int
    mean_risk: float
    worst_risk: float
    worst_point: ParameterPoint
    cell_risks: dict[str, float]


def parameter_grid(task: BenchmarkTask, density: int) -> tuple[ParameterPoint, ...]:
    if density < 2:
        raise ValueError("density must be at least two")
    alphas = np.linspace(*task.alpha_interval, density)
    amplitudes = np.linspace(
        -task.log_amplitude_bound, task.log_amplitude_bound, density
    )
    corrections = np.linspace(-task.correction_bound, task.correction_bound, density)
    return tuple(
        ParameterPoint(float(alpha), float(amplitude), float(correction))
        for alpha, amplitude, correction in product(alphas, amplitudes, corrections)
    )


def _fixed_parameters(point: ParameterPoint, n: int) -> ParameterBatch:
    return ParameterBatch(
        np.full(n, point.alpha),
        np.full(n, point.log_amplitude),
        np.full(n, point.correction),
    )


def train_summary_bayes(
    task: BenchmarkTask,
    *,
    bottleneck_dim: int,
    n_steps: int,
    batch_size: int,
    seed: int,
    learning_rate: float = 1e-3,
):
    import torch

    model = build_summary_system(bottleneck_dim=bottleneck_dim, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    losses = []
    model.train()
    for _ in range(n_steps):
        batch = sample_learning_batch(task, batch_size, rng, want_fields=False)
        inputs = torch.from_numpy(batch.log_widths)
        targets = torch.from_numpy(batch.parameters.alpha.astype(np.float32)).unsqueeze(1)
        loss = ((model(inputs) - targets) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return model, TrainingTrace("bayes", seed, tuple(losses), tuple([None] * n_steps))


def train_summary_minimax(
    task: BenchmarkTask,
    *,
    bottleneck_dim: int,
    n_steps: int,
    samples_per_cell: int,
    seed: int,
    adversary_density: int = 3,
    learning_rate: float = 1e-3,
):
    """Train on the empirically worst cell of a fixed declared grid each step."""

    import torch

    model = build_summary_system(bottleneck_dim=bottleneck_dim, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed + 50_000)
    grid = parameter_grid(task, adversary_density)
    losses = []
    worst_cells = []
    model.train()
    for _ in range(n_steps):
        alpha_values = np.repeat(
            np.asarray([point.alpha for point in grid]), samples_per_cell
        )
        amplitude_values = np.repeat(
            np.asarray([point.log_amplitude for point in grid]), samples_per_cell
        )
        correction_values = np.repeat(
            np.asarray([point.correction for point in grid]), samples_per_cell
        )
        parameters = ParameterBatch(
            alpha_values, amplitude_values, correction_values
        )
        total = len(grid) * samples_per_cell
        batch = sample_learning_batch(
            task,
            total,
            rng,
            want_fields=False,
            parameters=parameters,
        )
        predictions = model(torch.from_numpy(batch.log_widths)).reshape(
            len(grid), samples_per_cell
        )
        targets = torch.from_numpy(alpha_values.astype(np.float32)).reshape(
            len(grid), samples_per_cell
        )
        stacked = ((predictions - targets) ** 2).mean(dim=1)
        worst_index = int(torch.argmax(stacked.detach()).item())
        loss = stacked[worst_index]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        worst = grid[worst_index]
        losses.append(float(loss.item()))
        worst_cells.append((worst.alpha, worst.log_amplitude, worst.correction))
    return model, TrainingTrace("minimax", seed, tuple(losses), tuple(worst_cells))


def train_summary_group_dro(
    task: BenchmarkTask,
    *,
    bottleneck_dim: int,
    n_steps: int,
    samples_per_cell: int,
    seed: int,
    adversary_density: int = 3,
    learning_rate: float = 1e-3,
    adversary_rate: float = 10.0,
    minimum_weight: float = 1e-4,
):
    """Exponentiated-gradient group DRO on the declared parameter grid."""

    import torch

    if adversary_rate <= 0.0:
        raise ValueError("adversary_rate must be positive")
    model = build_summary_system(bottleneck_dim=bottleneck_dim, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed + 60_000)
    grid = parameter_grid(task, adversary_density)
    weights = np.full(len(grid), 1.0 / len(grid))
    alpha_values = np.repeat(
        np.asarray([point.alpha for point in grid]), samples_per_cell
    )
    amplitude_values = np.repeat(
        np.asarray([point.log_amplitude for point in grid]), samples_per_cell
    )
    correction_values = np.repeat(
        np.asarray([point.correction for point in grid]), samples_per_cell
    )
    parameters = ParameterBatch(alpha_values, amplitude_values, correction_values)
    total = len(grid) * samples_per_cell
    losses = []
    worst_cells = []
    model.train()
    for _ in range(n_steps):
        batch = sample_learning_batch(
            task,
            total,
            rng,
            want_fields=False,
            parameters=parameters,
        )
        predictions = model(torch.from_numpy(batch.log_widths)).reshape(
            len(grid), samples_per_cell
        )
        targets = torch.from_numpy(alpha_values.astype(np.float32)).reshape(
            len(grid), samples_per_cell
        )
        cell_losses = ((predictions - targets) ** 2).mean(dim=1)
        detached = cell_losses.detach().numpy()
        centered = detached - float(np.max(detached))
        weights *= np.exp(adversary_rate * centered)
        weights = np.maximum(weights, minimum_weight)
        weights /= weights.sum()
        loss = torch.sum(
            cell_losses * torch.from_numpy(weights.astype(np.float32))
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        worst_index = int(np.argmax(detached))
        worst = grid[worst_index]
        losses.append(float(loss.item()))
        worst_cells.append((worst.alpha, worst.log_amplitude, worst.correction))
    trace = TrainingTrace("group_dro", seed, tuple(losses), tuple(worst_cells))
    return model, trace, weights


def train_summary_smooth_max(
    task: BenchmarkTask,
    *,
    bottleneck_dim: int,
    n_steps: int,
    samples_per_cell: int,
    seed: int,
    adversary_density: int = 3,
    learning_rate: float = 1e-3,
    temperature: float = 0.005,
):
    """Train against a fixed log-sum-exp approximation to worst-cell risk."""

    import torch

    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    model = build_summary_system(bottleneck_dim=bottleneck_dim, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed + 70_000)
    grid = parameter_grid(task, adversary_density)
    alpha_values = np.repeat(
        np.asarray([point.alpha for point in grid]), samples_per_cell
    )
    parameters = ParameterBatch(
        alpha_values,
        np.repeat(
            np.asarray([point.log_amplitude for point in grid]), samples_per_cell
        ),
        np.repeat(
            np.asarray([point.correction for point in grid]), samples_per_cell
        ),
    )
    total = len(grid) * samples_per_cell
    losses = []
    worst_cells = []
    model.train()
    for _ in range(n_steps):
        batch = sample_learning_batch(
            task, total, rng, want_fields=False, parameters=parameters
        )
        predictions = model(torch.from_numpy(batch.log_widths)).reshape(
            len(grid), samples_per_cell
        )
        targets = torch.from_numpy(alpha_values.astype(np.float32)).reshape(
            len(grid), samples_per_cell
        )
        cell_losses = ((predictions - targets) ** 2).mean(dim=1)
        loss = temperature * torch.logsumexp(cell_losses / temperature, dim=0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        worst_index = int(torch.argmax(cell_losses.detach()).item())
        worst = grid[worst_index]
        losses.append(float(loss.item()))
        worst_cells.append((worst.alpha, worst.log_amplitude, worst.correction))
    return model, TrainingTrace(
        "smooth_max", seed, tuple(losses), tuple(worst_cells)
    )


def train_summary_score(
    task: BenchmarkTask,
    point: ParameterPoint,
    *,
    bottleneck_dim: int,
    n_steps: int,
    batch_size: int,
    seed: int,
    learning_rate: float = 1e-3,
):
    """Train a bottleneck to predict whitened exact local score vectors."""

    import torch
    from .structured import reference_wavenumber, sample_modes, score_modes

    task.validate_point(point)
    model = build_summary_system(
        bottleneck_dim=bottleneck_dim, output_dim=3, seed=seed
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed + 80_000)
    params = point.to_model(omega=task.omega)
    k_ref = reference_wavenumber(task.design)
    fisher = task.fisher(point)
    eigenvalues, eigenvectors = np.linalg.eigh(fisher)
    if np.min(eigenvalues) <= 0.0:
        raise ValueError("score training point must have a regular Fisher matrix")
    inverse_sqrt = eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T
    losses = []
    model.train()
    for _ in range(n_steps):
        log_widths = np.empty((batch_size, len(task.design)), dtype=np.float32)
        scores = np.zeros((batch_size, 3))
        for column, L in enumerate(task.design):
            modes = sample_modes(L, params, rng, k_ref=k_ref, n=batch_size)
            width = 2.0 * np.sum(np.abs(modes) ** 2, axis=1) / int(L) ** 2
            log_widths[:, column] = np.log(width).astype(np.float32)
            scores += score_modes(modes, L, params, k_ref=k_ref)[:, :3]
        targets = (scores @ inverse_sqrt).astype(np.float32)
        predictions = model(torch.from_numpy(log_widths))
        loss = ((predictions - torch.from_numpy(targets)) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return model, TrainingTrace(
        "score", seed, tuple(losses), tuple([None] * n_steps)
    )


def train_raw_score(
    task: BenchmarkTask,
    point: ParameterPoint,
    *,
    bottleneck_dim: int,
    n_steps: int,
    batch_size: int,
    seed: int,
    learning_rate: float = 1e-3,
):
    """Train a raw-field bottleneck to predict whitened exact score vectors."""

    import torch
    from .learning import build_raw_system
    from .structured import reference_wavenumber, sample_modes, score_modes
    from .testbed import field_from_modes

    task.validate_point(point)
    model = build_raw_system(
        task.design, bottleneck_dim=bottleneck_dim, output_dim=3, seed=seed
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed + 90_000)
    params = point.to_model(omega=task.omega)
    k_ref = reference_wavenumber(task.design)
    fisher = task.fisher(point)
    eigenvalues, eigenvectors = np.linalg.eigh(fisher)
    inverse_sqrt = eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T
    losses = []
    model.train()
    for _ in range(n_steps):
        fields = []
        scores = np.zeros((batch_size, 3))
        for L in task.design:
            modes = sample_modes(L, params, rng, k_ref=k_ref, n=batch_size)
            fields.append(
                torch.from_numpy(field_from_modes(modes, L).astype(np.float32))
            )
            scores += score_modes(modes, L, params, k_ref=k_ref)[:, :3]
        targets = torch.from_numpy((scores @ inverse_sqrt).astype(np.float32))
        predictions = model(tuple(fields))
        loss = ((predictions - targets) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return model, TrainingTrace(
        "raw_score", seed, tuple(losses), tuple([None] * n_steps)
    )


def train_spectral_power_score(
    task: BenchmarkTask,
    point: ParameterPoint,
    *,
    bottleneck_dim: int,
    n_steps: int,
    batch_size: int,
    seed: int,
    learning_rate: float = 1e-3,
):
    """Train the physics-aligned Fourier-power bottleneck on exact scores."""

    import torch
    from .learning import build_spectral_power_system
    from .structured import reference_wavenumber, sample_modes, score_modes
    from .testbed import field_from_modes

    task.validate_point(point)
    model = build_spectral_power_system(
        task, point, bottleneck_dim=bottleneck_dim, output_dim=3, seed=seed
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed + 100_000)
    params = point.to_model(omega=task.omega)
    k_ref = reference_wavenumber(task.design)
    fisher = task.fisher(point)
    eigenvalues, eigenvectors = np.linalg.eigh(fisher)
    inverse_sqrt = eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T
    losses = []
    model.train()
    for _ in range(n_steps):
        fields = []
        scores = np.zeros((batch_size, 3))
        for L in task.design:
            modes = sample_modes(L, params, rng, k_ref=k_ref, n=batch_size)
            fields.append(
                torch.from_numpy(field_from_modes(modes, L).astype(np.float32))
            )
            scores += score_modes(modes, L, params, k_ref=k_ref)[:, :3]
        targets = torch.from_numpy((scores @ inverse_sqrt).astype(np.float32))
        predictions = model(tuple(fields))
        loss = ((predictions - targets) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return model, TrainingTrace(
        "spectral_score", seed, tuple(losses), tuple([None] * n_steps)
    )


def train_shared_spectral_power_score(
    task: BenchmarkTask,
    reference_point: ParameterPoint,
    training_points: tuple[ParameterPoint, ...],
    *,
    bottleneck_dim: int,
    n_steps: int,
    batch_size_per_point: int,
    seed: int,
    learning_rate: float = 1e-3,
):
    """Train one encoder with point-specific heads across local experiments."""

    import torch
    import torch.nn as nn
    from .learning import build_spectral_power_system
    from .structured import reference_wavenumber, sample_modes, score_modes
    from .testbed import field_from_modes

    if len(training_points) < 2:
        raise ValueError("at least two training points are required")
    task.validate_point(reference_point)
    for point in training_points:
        task.validate_point(point)
    model = build_spectral_power_system(
        task,
        reference_point,
        bottleneck_dim=bottleneck_dim,
        output_dim=3,
        seed=seed,
    )
    model.heads = nn.ModuleList(
        [nn.Linear(bottleneck_dim, 3) for _ in training_points]
    )
    parameters = list(model.encoder.parameters()) + list(model.heads.parameters())
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    rng = np.random.default_rng(seed + 110_000)
    k_ref = reference_wavenumber(task.design)
    losses = []
    model.train()
    for _ in range(n_steps):
        point_losses = []
        for head, point in zip(model.heads, training_points):
            params = point.to_model(omega=task.omega)
            fisher = task.fisher(point)
            eigenvalues, eigenvectors = np.linalg.eigh(fisher)
            inverse_sqrt = (
                eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T
            )
            fields = []
            scores = np.zeros((batch_size_per_point, 3))
            for L in task.design:
                modes = sample_modes(
                    L, params, rng, k_ref=k_ref, n=batch_size_per_point
                )
                fields.append(
                    torch.from_numpy(field_from_modes(modes, L).astype(np.float32))
                )
                scores += score_modes(modes, L, params, k_ref=k_ref)[:, :3]
            targets = torch.from_numpy((scores @ inverse_sqrt).astype(np.float32))
            point_losses.append(((head(model.encode(tuple(fields))) - targets) ** 2).mean())
        loss = torch.stack(point_losses).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return model, TrainingTrace(
        "shared_spectral_score", seed, tuple(losses), tuple([None] * n_steps)
    )


def evaluate_summary_risk(
    model,
    task: BenchmarkTask,
    *,
    grid_density: int,
    n_per_cell: int,
    seed: int,
) -> RiskEvaluation:
    """Independent deterministic-grid risk evaluation."""

    import torch

    rng = np.random.default_rng(seed)
    grid = parameter_grid(task, grid_density)
    risks = {}
    model.eval()
    with torch.no_grad():
        for index, point in enumerate(grid):
            batch = sample_learning_batch(
                task,
                n_per_cell,
                rng,
                want_fields=False,
                parameters=_fixed_parameters(point, n_per_cell),
            )
            predictions = model(torch.from_numpy(batch.log_widths)).numpy().ravel()
            risk = float(np.mean((predictions - point.alpha) ** 2))
            risks[f"{point.alpha:.8g},{point.log_amplitude:.8g},{point.correction:.8g}"] = risk
    worst_key = max(risks, key=risks.get)
    worst_values = tuple(float(value) for value in worst_key.split(","))
    return RiskEvaluation(
        grid_density=grid_density,
        n_per_cell=n_per_cell,
        mean_risk=float(np.mean(list(risks.values()))),
        worst_risk=risks[worst_key],
        worst_point=ParameterPoint(*worst_values),
        cell_risks=risks,
    )
