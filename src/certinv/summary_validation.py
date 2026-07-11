"""Simulation validation for global log-width summary distributions."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from .baselines import DESIGN
from .structured import LogCorrectionParameters, reference_wavenumber, sample_modes


def sample_logwidth_ladder(
    params: LogCorrectionParameters,
    *,
    n: int,
    seed: int,
    design: Sequence[int | float] = DESIGN,
) -> NDArray[np.float64]:
    """Sample exact log-width summaries without constructing real fields."""

    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    k_ref = reference_wavenumber(design)
    summaries = np.empty((n, len(design)))
    for column, L in enumerate(design):
        modes = sample_modes(L, params, rng, k_ref=k_ref, n=n)
        width = 2.0 * np.sum(np.abs(modes) ** 2, axis=1) / int(L) ** 2
        summaries[:, column] = np.log(width)
    return summaries


def knn_kl_divergence(
    first: ArrayLike,
    second: ArrayLike,
    *,
    neighbors: int = 5,
    standardize: bool = True,
) -> float:
    """Estimate ``KL(P_first || P_second)`` using k-nearest neighbours.

    The estimator is signed in finite samples and is not clipped at zero.
    Pooled affine standardization is invertible and therefore leaves the
    population KL unchanged while improving tree geometry.
    """

    x = np.asarray(first, dtype=float)
    y = np.asarray(second, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("samples must be matrices with equal feature dimension")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("samples must be finite")
    n, m = x.shape[0], y.shape[0]
    if neighbors < 1 or neighbors >= min(n, m):
        raise ValueError("neighbors must be positive and smaller than both samples")
    if standardize:
        pooled = np.vstack((x, y))
        mean = pooled.mean(axis=0)
        scale = pooled.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        x = (x - mean) / scale
        y = (y - mean) / scale

    own_tree = cKDTree(x)
    other_tree = cKDTree(y)
    # The closest own-sample point is the query itself, hence k+1.
    own_distances = own_tree.query(x, k=neighbors + 1, workers=-1)[0][:, -1]
    other_distances = other_tree.query(x, k=neighbors, workers=-1)[0]
    if neighbors > 1:
        other_distances = other_distances[:, -1]
    epsilon = np.finfo(float).tiny
    dimension = x.shape[1]
    return float(
        dimension
        * np.mean(
            np.log(np.maximum(other_distances, epsilon))
            - np.log(np.maximum(own_distances, epsilon))
        )
        + np.log(m / (n - 1.0))
    )

