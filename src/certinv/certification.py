"""Frozen-representation certification against exact benchmark scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .benchmark import BenchmarkTask, ParameterPoint
from .information import (
    cross_fitted_linear_conditional_scores,
    effective_information,
    induced_fisher_cross_moment,
    induced_fisher_from_conditional_scores,
)
from .structured import reference_wavenumber, score_modes


@dataclass(frozen=True)
class RepresentationCertificate:
    point: ParameterPoint
    omega: float
    full_fisher: np.ndarray
    induced_cross_moment_fisher: np.ndarray
    induced_prediction_fisher: np.ndarray
    full_effective_information: float
    induced_effective_information: float | None
    information_fraction: float | None
    prediction_effective_information: float
    prediction_information_fraction: float
    relative_matrix_disagreement: float
    minimum_induced_eigenvalue: float
    data_processing_violation: bool


@dataclass(frozen=True)
class AnalyticLinearCertificate:
    """Exact second-moment lower bound for a linear representation."""

    full_fisher: np.ndarray
    linear_induced_fisher: np.ndarray
    full_effective_information: float
    linear_effective_information: float
    information_fraction_lower_bound: float
    representation_rank: int
    minimum_residual_eigenvalue: float


def analytic_linear_score_certificate(
    encoder_weight: np.ndarray,
    score_weight: np.ndarray,
    *,
    feature_covariance: np.ndarray | None = None,
    target: int = 0,
    nuisances: tuple[int, ...] = (1, 2),
) -> AnalyticLinearCertificate:
    """Certify the best linear score readout from ``Z = X A``.

    ``encoder_weight`` has shape ``(bottleneck,input)`` and ``score_weight``
    has shape ``(input,p)``. ``feature_covariance`` is identity by default and
    may be a diagonal vector or full matrix. The returned covariance of the
    best linear score readout is a population lower bound on representation
    information, since nonlinear conditional-score regression can improve it.
    """

    encoder = np.asarray(encoder_weight, dtype=float)
    score = np.asarray(score_weight, dtype=float)
    if encoder.ndim != 2 or score.ndim != 2:
        raise ValueError("encoder_weight and score_weight must be matrices")
    if encoder.shape[1] != score.shape[0]:
        raise ValueError("encoder input dimension must match score rows")
    if not np.all(np.isfinite(encoder)) or not np.all(np.isfinite(score)):
        raise ValueError("weights must be finite")
    input_dim = score.shape[0]
    diagonal_covariance = None
    if feature_covariance is None:
        diagonal_covariance = np.ones(input_dim)
        covariance = None
    else:
        covariance = np.asarray(feature_covariance, dtype=float)
        if covariance.ndim == 1:
            if covariance.shape != (input_dim,):
                raise ValueError("diagonal feature covariance has wrong length")
            if not np.all(np.isfinite(covariance)) or np.min(covariance) <= 0.0:
                raise ValueError("feature_covariance must be positive definite")
            diagonal_covariance = covariance
            covariance = None
        else:
            if covariance.shape != (input_dim, input_dim):
                raise ValueError("feature_covariance has wrong shape")
            if not np.all(np.isfinite(covariance)):
                raise ValueError("feature_covariance must be finite")
            covariance = 0.5 * (covariance + covariance.T)
            if np.min(np.linalg.eigvalsh(covariance)) <= 0.0:
                raise ValueError("feature_covariance must be positive definite")
    basis = encoder.T
    if diagonal_covariance is not None:
        covariance_basis = diagonal_covariance[:, None] * basis
        covariance_score = diagonal_covariance[:, None] * score
    else:
        covariance_basis = covariance @ basis
        covariance_score = covariance @ score
    representation_covariance = basis.T @ covariance_basis
    gram_inverse = np.linalg.pinv(representation_covariance, hermitian=True)
    score_representation_cross = score.T @ covariance_basis
    induced = (
        score_representation_cross
        @ gram_inverse
        @ score_representation_cross.T
    )
    induced = 0.5 * (induced + induced.T)
    full = score.T @ covariance_score
    full = 0.5 * (full + full.T)
    residual = full - induced
    residual = 0.5 * (residual + residual.T)
    full_effective = effective_information(full, target=target, nuisances=nuisances)
    linear_effective = effective_information(
        induced, target=target, nuisances=nuisances
    )
    return AnalyticLinearCertificate(
        full_fisher=full,
        linear_induced_fisher=induced,
        full_effective_information=full_effective,
        linear_effective_information=linear_effective,
        information_fraction_lower_bound=linear_effective / full_effective,
        representation_rank=int(np.linalg.matrix_rank(encoder)),
        minimum_residual_eigenvalue=float(np.min(np.linalg.eigvalsh(residual))),
    )


def certify_score_arrays(
    representation: np.ndarray,
    full_scores: np.ndarray,
    full_fisher: np.ndarray,
    point: ParameterPoint,
    *,
    omega: float,
    seed: int,
    folds: int = 5,
) -> RepresentationCertificate:
    """Certify any frozen representation paired with exact local scores."""

    features = _quadratic_features(np.asarray(representation, dtype=float))
    scores = np.asarray(full_scores, dtype=float)
    predictions = cross_fitted_linear_conditional_scores(
        features, scores, folds=folds, seed=seed, ridge=1e-5
    )
    cross = induced_fisher_cross_moment(predictions, scores)
    prediction = induced_fisher_from_conditional_scores(predictions)
    full = np.asarray(full_fisher, dtype=float)
    full_effective = effective_information(full, target=0, nuisances=(1, 2))
    try:
        induced_effective = effective_information(cross, target=0, nuisances=(1, 2))
    except ValueError:
        induced_effective = None
    prediction_effective = effective_information(
        prediction, target=0, nuisances=(1, 2)
    )
    disagreement = float(np.linalg.norm(cross - prediction) / np.linalg.norm(cross))
    return RepresentationCertificate(
        point=point,
        omega=omega,
        full_fisher=full,
        induced_cross_moment_fisher=cross,
        induced_prediction_fisher=prediction,
        full_effective_information=full_effective,
        induced_effective_information=induced_effective,
        information_fraction=(
            None if induced_effective is None else induced_effective / full_effective
        ),
        prediction_effective_information=prediction_effective,
        prediction_information_fraction=prediction_effective / full_effective,
        relative_matrix_disagreement=disagreement,
        minimum_induced_eigenvalue=float(np.min(np.linalg.eigvalsh(cross))),
        data_processing_violation=bool(
            induced_effective is not None and induced_effective > full_effective
        ),
    )


def _quadratic_features(representation: np.ndarray) -> np.ndarray:
    columns = [representation]
    columns.append(
        np.column_stack(
            [
                representation[:, first] * representation[:, second]
                for first in range(representation.shape[1])
                for second in range(first, representation.shape[1])
            ]
        )
    )
    return np.column_stack(columns)


def certify_summary_representation(
    model,
    task: BenchmarkTask,
    point: ParameterPoint,
    *,
    n: int,
    seed: int,
    folds: int = 5,
) -> RepresentationCertificate:
    """Certify a frozen summary bottleneck at one regular fixed-omega cell."""

    import torch

    batch = task.sample(point, n=n, seed=seed)
    model.eval()
    with torch.no_grad():
        representation = model.encode(
            torch.from_numpy(batch.log_widths().astype(np.float32))
        ).numpy().astype(float)
    params = point.to_model(omega=task.omega)
    k_ref = reference_wavenumber(task.design)
    scores = np.zeros((n, 3))
    for L, modes in batch.modes_by_size.items():
        scores += score_modes(modes, L, params, k_ref=k_ref)[:, :3]
    full = task.fisher(point)
    return certify_score_arrays(
        representation,
        scores,
        full,
        point,
        omega=task.omega,
        seed=seed + 1_000,
        folds=folds,
    )


def certify_raw_representation(
    model,
    task: BenchmarkTask,
    point: ParameterPoint,
    *,
    n: int,
    seed: int,
    folds: int = 5,
) -> RepresentationCertificate:
    """Certify a frozen raw-field bottleneck at one regular task cell."""

    import torch

    batch = task.sample(point, n=n, seed=seed)
    model.eval()
    with torch.no_grad():
        fields = tuple(
            torch.from_numpy(field.astype(np.float32))
            for field in batch.fields().values()
        )
        representation = model.encode(fields).numpy().astype(float)
    params = point.to_model(omega=task.omega)
    k_ref = reference_wavenumber(task.design)
    scores = np.zeros((n, 3))
    for L, modes in batch.modes_by_size.items():
        scores += score_modes(modes, L, params, k_ref=k_ref)[:, :3]
    full = task.fisher(point)
    return certify_score_arrays(
        representation,
        scores,
        full,
        point,
        omega=task.omega,
        seed=seed + 1_000,
        folds=folds,
    )
