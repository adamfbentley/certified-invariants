"""Simulation streams and bottlenecked models for benchmark training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .benchmark import BenchmarkTask
from .structured import reference_wavenumber
from .testbed import k_grid


@dataclass(frozen=True)
class ParameterBatch:
    alpha: NDArray[np.float64]
    log_amplitude: NDArray[np.float64]
    correction: NDArray[np.float64]

    def matrix(self) -> NDArray[np.float64]:
        return np.column_stack((self.alpha, self.log_amplitude, self.correction))


@dataclass(frozen=True)
class LearningBatch:
    parameters: ParameterBatch
    log_widths: NDArray[np.float32]
    fields: tuple[NDArray[np.float32], ...] | None

    @property
    def size(self) -> int:
        return self.parameters.alpha.size


def sample_parameter_batch(
    task: BenchmarkTask,
    n: int,
    rng: np.random.Generator,
    *,
    alpha: float | None = None,
    log_amplitude: float | None = None,
    correction: float | None = None,
) -> ParameterBatch:
    """Sample a product prior, with optional fixed coordinates."""

    if n <= 0:
        raise ValueError("n must be positive")
    alpha_values = (
        rng.uniform(*task.alpha_interval, size=n)
        if alpha is None
        else np.full(n, alpha, dtype=float)
    )
    amplitude_values = (
        rng.uniform(-task.log_amplitude_bound, task.log_amplitude_bound, size=n)
        if log_amplitude is None
        else np.full(n, log_amplitude, dtype=float)
    )
    correction_values = (
        rng.uniform(-task.correction_bound, task.correction_bound, size=n)
        if correction is None
        else np.full(n, correction, dtype=float)
    )
    # Reuse task-bound validation on extremes/fixed coordinates.
    from .benchmark import ParameterPoint

    for index in (int(np.argmin(alpha_values)), int(np.argmax(alpha_values))):
        task.validate_point(
            ParameterPoint(
                float(alpha_values[index]),
                float(amplitude_values[index]),
                float(correction_values[index]),
            )
        )
    return ParameterBatch(alpha_values, amplitude_values, correction_values)


def sample_learning_batch(
    task: BenchmarkTask,
    n: int,
    rng: np.random.Generator,
    *,
    want_fields: bool,
    parameters: ParameterBatch | None = None,
) -> LearningBatch:
    """Vectorized exact sampling for heterogeneous parameter batches."""

    if parameters is None:
        parameters = sample_parameter_batch(task, n, rng)
    elif parameters.alpha.size != n:
        raise ValueError("parameter batch size does not match n")
    k_ref = reference_wavenumber(task.design)
    z = 1.0 + 2.0 * parameters.alpha
    log_widths = np.empty((n, len(task.design)), dtype=np.float32)
    fields = [] if want_fields else None
    for column, L_value in enumerate(task.design):
        L = int(L_value)
        _, k = k_grid(L)
        normalized = k / k_ref
        log_spectral_density = (
            parameters.log_amplitude[:, None]
            - z[:, None] * np.log(k)[None, :]
            + parameters.correction[:, None] * normalized[None, :] ** task.omega
        )
        variance = L * np.exp(log_spectral_density)
        modes = (
            rng.normal(size=variance.shape) + 1j * rng.normal(size=variance.shape)
        ) * np.sqrt(variance / 2.0)
        width = 2.0 * np.sum(np.abs(modes) ** 2, axis=1) / L**2
        log_widths[:, column] = np.log(width).astype(np.float32)
        if fields is not None:
            coefficients = np.zeros((n, L // 2 + 1), dtype=complex)
            coefficients[:, 1 : modes.shape[1] + 1] = modes
            fields.append(np.fft.irfft(coefficients, n=L, axis=-1).astype(np.float32))
    return LearningBatch(parameters, log_widths, None if fields is None else tuple(fields))


def build_summary_system(
    *,
    bottleneck_dim: int,
    output_dim: int = 1,
    hidden: int = 64,
    seed: int = 0,
):
    """Return a torch module with explicit ``encode`` and ``predict`` APIs."""

    if bottleneck_dim <= 0:
        raise ValueError("bottleneck_dim must be positive")
    if output_dim <= 0:
        raise ValueError("output_dim must be positive")
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)

    class SummarySystem(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(7, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, bottleneck_dim),
            )
            self.head = nn.Sequential(
                nn.Linear(bottleneck_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, output_dim),
            )

        def encode(self, summaries):
            return self.encoder(summaries)

        def predict_from_representation(self, representation):
            return self.head(representation)

        def forward(self, summaries):
            return self.predict_from_representation(self.encode(summaries))

    return SummarySystem()


def build_raw_system(
    design: Sequence[int] = (32, 48, 64, 96, 128, 192, 256),
    *,
    bottleneck_dim: int,
    output_dim: int = 1,
    channels: int = 12,
    hidden: int = 64,
    seed: int = 0,
):
    """Return a per-size convolutional encoder with an explicit bottleneck."""

    if bottleneck_dim <= 0:
        raise ValueError("bottleneck_dim must be positive")
    if output_dim <= 0:
        raise ValueError("output_dim must be positive")
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)

    class RawSystem(nn.Module):
        def __init__(self):
            super().__init__()
            self.per_size = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv1d(1, 8, kernel_size=5, padding=2),
                        nn.ReLU(),
                        nn.Conv1d(8, channels, kernel_size=5, padding=2),
                        nn.ReLU(),
                    )
                    for _ in design
                ]
            )
            self.bottleneck = nn.Sequential(
                nn.Linear(channels * len(design), hidden),
                nn.ReLU(),
                nn.Linear(hidden, bottleneck_dim),
            )
            self.head = nn.Sequential(
                nn.Linear(bottleneck_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, output_dim),
            )

        def encode(self, fields):
            pooled = []
            for encoder, field in zip(self.per_size, fields):
                pooled.append(encoder(field.unsqueeze(1)).mean(dim=-1))
            return self.bottleneck(torch.cat(pooled, dim=1))

        def predict_from_representation(self, representation):
            return self.head(representation)

        def forward(self, fields):
            return self.predict_from_representation(self.encode(fields))

    return RawSystem()


def build_spectral_power_system(
    task: BenchmarkTask,
    point,
    *,
    bottleneck_dim: int,
    output_dim: int = 1,
    seed: int = 0,
):
    """Return a local learned bottleneck on centered Fourier powers.

    The Gaussian likelihood score is a rank-three linear functional of these
    features. A three-dimensional bottleneck can therefore represent the exact
    local answer without hard-coding its spectral weights.
    """

    if bottleneck_dim <= 0 or output_dim <= 0:
        raise ValueError("bottleneck_dim and output_dim must be positive")
    task.validate_point(point)
    import torch
    import torch.nn as nn

    from .structured import reference_wavenumber, spectrum
    from .testbed import k_grid

    torch.manual_seed(seed)
    params = point.to_model(omega=task.omega)
    k_ref = reference_wavenumber(task.design)
    expected_variances = []
    for L in task.design:
        _, k = k_grid(L)
        values = int(L) * spectrum(k, params, k_ref=k_ref)
        expected_variances.append(torch.from_numpy(values.astype(np.float32)))
    input_dim = int(sum(values.numel() for values in expected_variances))

    class SpectralPowerSystem(nn.Module):
        def __init__(self):
            super().__init__()
            for index, values in enumerate(expected_variances):
                self.register_buffer(f"expected_variance_{index}", values)
            self.encoder = nn.Linear(input_dim, bottleneck_dim)
            self.head = nn.Linear(bottleneck_dim, output_dim)

        def power_features(self, fields):
            features = []
            for index, field in enumerate(fields):
                coefficients = torch.fft.rfft(field, dim=-1)[:, 1:-1]
                variance = getattr(self, f"expected_variance_{index}")
                features.append(coefficients.abs().square() / variance - 1.0)
            return torch.cat(features, dim=1)

        def encode(self, fields):
            return self.encoder(self.power_features(fields))

        def predict_from_representation(self, representation):
            return self.head(representation)

        def forward(self, fields):
            return self.predict_from_representation(self.encode(fields))

    return SpectralPowerSystem()


def spectral_score_weight_matrix(
    task: BenchmarkTask,
    point,
    *,
    whiten: bool = True,
) -> NDArray[np.float64]:
    """Return the exact score operator on centered Fourier-power features."""

    from .structured import (
        log_spectral_gradients,
        reference_wavenumber,
    )
    from .testbed import k_grid

    task.validate_point(point)
    params = point.to_model(omega=task.omega)
    k_ref = reference_wavenumber(task.design)
    blocks = []
    for L in task.design:
        _, k = k_grid(L)
        blocks.append(log_spectral_gradients(k, params, k_ref=k_ref)[:, :3])
    weights = np.vstack(blocks)
    if not whiten:
        return weights
    fisher = task.fisher(point)
    eigenvalues, eigenvectors = np.linalg.eigh(fisher)
    inverse_sqrt = eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T
    return weights @ inverse_sqrt


def frozen_representations(model, batch: LearningBatch) -> NDArray[np.float64]:
    """Extract a frozen bottleneck from either public benchmark model type."""

    import torch

    model.eval()
    with torch.no_grad():
        if batch.fields is None:
            representation = model.encode(torch.from_numpy(batch.log_widths))
        else:
            tensors = tuple(torch.from_numpy(field) for field in batch.fields)
            representation = model.encode(tensors)
    return representation.numpy().astype(float)
