"""Inherited benign-regime estimator baselines on the clean testbed.

These models reproduce experiment 81's summary MLP and raw-field CNN.  Their
RMSE divided by a local ``1/sqrt(I)`` scale is retained only as a historical
diagnostic for G-00-4; it is not an induced-information certificate.  New
representation claims must use :mod:`certinv.information`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .testbed import SpectralParameters, exact_width_squared, fisher_information_design


DESIGN = (32, 48, 64, 96, 128, 192, 256)
ALPHA_BOUNDS = (0.35, 0.65)
LOG_SCALE_BOUNDS = (0.0, float(np.log(10.0)))
OMEGA_BOUNDS = (0.3, 2.5)


@dataclass(frozen=True)
class Evaluation:
    rmse: float
    predictions: NDArray[np.float64]
    targets: NDArray[np.float64]


def sample_benign_batch(
    batch_size: int,
    rng: np.random.Generator,
    *,
    design: Sequence[int] = DESIGN,
    want_fields: bool = False,
) -> tuple[NDArray[np.float32], list[NDArray[np.float32]] | None, NDArray[np.float64]]:
    """Sample the inherited ``nu2=0`` prior with identical RNG ordering."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    alpha = rng.uniform(*ALPHA_BOUNDS, size=batch_size)
    log_d = rng.uniform(*LOG_SCALE_BOUNDS, size=batch_size)
    log_nu = rng.uniform(*LOG_SCALE_BOUNDS, size=batch_size)
    # Drawn in the inherited code even though omega is inactive at nu2=0.
    rng.uniform(*OMEGA_BOUNDS, size=batch_size)
    z = 1.0 + 2.0 * alpha
    amplitude = np.exp(log_d - log_nu)

    log_widths = np.empty((batch_size, len(design)), dtype=np.float32)
    fields: list[NDArray[np.float32]] | None = [] if want_fields else None
    for column, L in enumerate(design):
        indices = np.arange(1, int(L) // 2)
        k = 2.0 * np.pi * indices / int(L)
        spectral_density = amplitude[:, None] * k[None, :] ** (-z[:, None])
        variance = int(L) * spectral_density
        real = rng.normal(size=variance.shape) * np.sqrt(variance / 2.0)
        imag = rng.normal(size=variance.shape) * np.sqrt(variance / 2.0)
        modes = real + 1j * imag
        # Parseval gives the identical width without constructing a field.
        width = 2.0 * np.sum(np.abs(modes) ** 2, axis=1) / int(L) ** 2
        log_widths[:, column] = np.log(width).astype(np.float32)
        if fields is not None:
            coefficients = np.zeros((batch_size, int(L) // 2 + 1), dtype=complex)
            coefficients[:, 1 : modes.shape[1] + 1] = modes
            field = np.fft.irfft(coefficients, n=int(L), axis=-1)
            fields.append(field.astype(np.float32))
    return log_widths, fields, alpha


def _torch():
    import torch

    return torch


def build_summary_mlp(*, seed: int, hidden: int = 64):
    torch = _torch()
    import torch.nn as nn

    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(len(DESIGN), hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 1),
    )


def train_summary_mlp(
    *,
    n_steps: int = 4_000,
    batch_size: int = 256,
    seed: int = 0,
    learning_rate: float = 1e-3,
):
    torch = _torch()
    model = build_summary_mlp(seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(n_steps):
        summaries, _, alpha = sample_benign_batch(batch_size, rng)
        x = torch.from_numpy(summaries)
        target = torch.from_numpy(alpha.astype(np.float32)).unsqueeze(1)
        loss = ((model(x) - target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def evaluate_summary_mlp(model, *, n_test: int = 4_000, seed: int = 0) -> Evaluation:
    torch = _torch()
    rng = np.random.default_rng(seed + 999_999)
    summaries, _, alpha = sample_benign_batch(n_test, rng)
    model.eval()
    with torch.no_grad():
        predictions = model(torch.from_numpy(summaries)).numpy().ravel()
    rmse = float(np.sqrt(np.mean((predictions - alpha) ** 2)))
    return Evaluation(rmse, predictions.astype(float), alpha)


class PerSizeCNN:
    """One inherited convolutional encoder per lattice size."""

    def __init__(self, *, seed: int, feature_count: int = 12):
        torch = _torch()
        import torch.nn as nn

        torch.manual_seed(seed)
        self.encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(1, 8, kernel_size=5, padding=2),
                    nn.ReLU(),
                    nn.Conv1d(8, feature_count, kernel_size=5, padding=2),
                    nn.ReLU(),
                )
                for _ in DESIGN
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(feature_count * len(DESIGN), 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    @property
    def parameters(self):
        return list(self.encoders.parameters()) + list(self.head.parameters())

    def train(self) -> None:
        self.encoders.train()
        self.head.train()

    def eval(self) -> None:
        self.encoders.eval()
        self.head.eval()

    def __call__(self, fields: list[NDArray[np.float32]]):
        torch = _torch()
        pooled = []
        for encoder, field in zip(self.encoders, fields):
            values = torch.from_numpy(field).unsqueeze(1)
            pooled.append(encoder(values).mean(dim=-1))
        return self.head(torch.cat(pooled, dim=1))


def train_cnn(
    *,
    n_steps: int = 4_000,
    batch_size: int = 256,
    seed: int = 0,
    learning_rate: float = 1e-3,
) -> PerSizeCNN:
    torch = _torch()
    model = PerSizeCNN(seed=seed)
    optimizer = torch.optim.Adam(model.parameters, lr=learning_rate)
    rng = np.random.default_rng(seed + 5)
    model.train()
    for _ in range(n_steps):
        _, fields, alpha = sample_benign_batch(batch_size, rng, want_fields=True)
        assert fields is not None
        target = torch.from_numpy(alpha.astype(np.float32)).unsqueeze(1)
        loss = ((model(fields) - target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def evaluate_cnn(model: PerSizeCNN, *, n_test: int = 4_000, seed: int = 0) -> Evaluation:
    torch = _torch()
    rng = np.random.default_rng(seed + 999_998)
    _, fields, alpha = sample_benign_batch(n_test, rng, want_fields=True)
    assert fields is not None
    model.eval()
    with torch.no_grad():
        predictions = model(fields).numpy().ravel()
    rmse = float(np.sqrt(np.mean((predictions - alpha) ** 2)))
    return Evaluation(rmse, predictions.astype(float), alpha)


def raw_local_rmse_scale() -> float:
    """Inherited local reference at alpha=.5, unit amplitude, fixed omega."""

    params = SpectralParameters(alpha=0.5, correction_ratio=0.0, omega=1.0)
    fisher = fisher_information_design(DESIGN, params)
    return float(1.0 / np.sqrt(fisher[0, 0]))


def summary_local_rmse_scale(*, n_samples: int = 600, seed: int = 777) -> float:
    """Reproduce the inherited delta-method summary reference.

    This remains approximate and is intentionally named a local scale rather
    than an exact summary-information certificate.
    """

    rng = np.random.default_rng(seed)
    center = SpectralParameters(alpha=0.5, correction_ratio=0.0, omega=1.0)
    step = 5e-5  # legacy z step 1e-4 equals alpha step 5e-5
    information = 0.0
    for L in DESIGN:
        plus = SpectralParameters(alpha=center.alpha + step)
        minus = SpectralParameters(alpha=center.alpha - step)
        derivative = (
            np.log(exact_width_squared(L, plus))
            - np.log(exact_width_squared(L, minus))
        ) / (2.0 * step)

        log_widths = []
        indices = np.arange(1, int(L) // 2)
        k = 2.0 * np.pi * indices / int(L)
        density = k ** (-center.z)
        variance = int(L) * density
        for _ in range(n_samples):
            real = rng.normal(size=variance.shape) * np.sqrt(variance / 2.0)
            imag = rng.normal(size=variance.shape) * np.sqrt(variance / 2.0)
            coefficients = np.zeros(int(L) // 2 + 1, dtype=complex)
            coefficients[1 : indices.size + 1] = real + 1j * imag
            field = np.fft.irfft(coefficients, n=int(L))
            log_widths.append(np.log(np.mean(field**2)))
        sigma = np.std(log_widths, ddof=1)
        information += (derivative / sigma) ** 2
    return float(1.0 / np.sqrt(information))
