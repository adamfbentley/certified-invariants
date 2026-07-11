"""Information accounting for learned representations.

For a deterministic representation ``T = f(X)`` and full-data likelihood
score ``s(X)``, the induced score is the conditional expectation

    s_T(T) = E[s(X) | T].

Consequently ``I_T = E[s_T s_T.T]``.  This module implements that population
identity, nuisance Schur complements, and cross-fitted regression helpers for
estimating the conditional score.  It deliberately does not translate Fisher
information into Bayes or minimax risk: those are separate estimands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


FitPredict = Callable[
    [NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    NDArray[np.float64],
]


def _square_matrix(matrix: ArrayLike, *, name: str) -> NDArray[np.float64]:
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if not np.allclose(array, array.T, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be symmetric")
    return 0.5 * (array + array.T)


def _indices(size: int, indices: Sequence[int], *, name: str) -> tuple[int, ...]:
    result = tuple(int(index) for index in indices)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicate indices")
    if any(index < 0 or index >= size for index in result):
        raise IndexError(f"{name} contains an out-of-range index")
    return result


def effective_information(
    fisher: ArrayLike,
    *,
    target: int,
    nuisances: Sequence[int] = (),
    require_full_rank: bool = True,
    rcond: float = 1e-12,
) -> float:
    """Return target information after projecting out nuisance scores.

    This is the Schur complement ``I_tt - I_tn I_nn^-1 I_nt``.  By
    default a singular nuisance block raises an error because a pseudoinverse
    can hide a nonregular boundary such as free ``omega`` at zero correction
    amplitude.  Set ``require_full_rank=False`` only when the intended
    tangent-space quotient has been justified separately.
    """

    matrix = _square_matrix(fisher, name="fisher")
    target_index = int(target)
    if target_index < 0 or target_index >= matrix.shape[0]:
        raise IndexError("target is out of range")
    nuisance_indices = _indices(matrix.shape[0], nuisances, name="nuisances")
    if target_index in nuisance_indices:
        raise ValueError("target cannot also be a nuisance")
    if not nuisance_indices:
        return float(matrix[target_index, target_index])

    nuisance_block = matrix[np.ix_(nuisance_indices, nuisance_indices)]
    rank = np.linalg.matrix_rank(nuisance_block, tol=rcond)
    if require_full_rank and rank < len(nuisance_indices):
        raise ValueError(
            "nuisance Fisher block is singular; declare a regular chart or "
            "set require_full_rank=False after handling the boundary"
        )
    inverse = np.linalg.pinv(nuisance_block, rcond=rcond, hermitian=True)
    cross = matrix[target_index, nuisance_indices]
    value = float(matrix[target_index, target_index] - cross @ inverse @ cross.T)
    tolerance = 1e-10 * max(1.0, abs(float(matrix[target_index, target_index])))
    if value < -tolerance:
        raise ValueError("Schur complement is negative; Fisher matrix is not PSD")
    return max(0.0, value)


def efficient_score_coefficients(
    fisher: ArrayLike,
    *,
    target: int,
    nuisances: Sequence[int] = (),
    require_full_rank: bool = True,
    rcond: float = 1e-12,
) -> NDArray[np.float64]:
    """Coefficients mapping a full score vector to the efficient score."""

    matrix = _square_matrix(fisher, name="fisher")
    target_index = int(target)
    nuisance_indices = _indices(matrix.shape[0], nuisances, name="nuisances")
    # Reuse validation, including the regular-boundary check.
    effective_information(
        matrix,
        target=target_index,
        nuisances=nuisance_indices,
        require_full_rank=require_full_rank,
        rcond=rcond,
    )
    coefficients = np.zeros(matrix.shape[0], dtype=float)
    coefficients[target_index] = 1.0
    if nuisance_indices:
        nuisance_block = matrix[np.ix_(nuisance_indices, nuisance_indices)]
        inverse = np.linalg.pinv(nuisance_block, rcond=rcond, hermitian=True)
        coefficients[list(nuisance_indices)] = -inverse @ matrix[
            nuisance_indices, target_index
        ]
    return coefficients


def induced_fisher_from_conditional_scores(
    conditional_scores: ArrayLike,
    *,
    center: bool = True,
) -> NDArray[np.float64]:
    """Estimate ``E[E[s|T] E[s|T].T]`` from held-out predictions.

    Centering is appropriate for finite samples because a regular score has
    population mean zero.  Predictions must be out-of-sample (normally
    cross-fitted); in-sample predictions can create an upward leakage bias.
    """

    predictions = np.asarray(conditional_scores, dtype=float)
    if predictions.ndim == 1:
        predictions = predictions[:, None]
    if predictions.ndim != 2 or predictions.shape[0] < 2:
        raise ValueError("conditional_scores must have shape (n >= 2, p)")
    if not np.all(np.isfinite(predictions)):
        raise ValueError("conditional_scores must be finite")
    if center:
        predictions = predictions - predictions.mean(axis=0, keepdims=True)
    return predictions.T @ predictions / predictions.shape[0]


def induced_fisher_cross_moment(
    conditional_scores: ArrayLike,
    full_scores: ArrayLike,
    *,
    center: bool = True,
) -> NDArray[np.float64]:
    """Estimate induced Fisher information using ``E[E[s|T] s.T]``.

    With genuinely held-out conditional-score predictions this cross moment
    avoids the positive null bias of squaring a noisy fitted prediction.  Its
    finite-sample value need not be positive semidefinite, so uncertainty must
    be reported and it should not be silently projected or clipped.
    """

    predictions = np.asarray(conditional_scores, dtype=float)
    scores = np.asarray(full_scores, dtype=float)
    if predictions.ndim == 1:
        predictions = predictions[:, None]
    if scores.ndim == 1:
        scores = scores[:, None]
    if predictions.ndim != 2 or scores.ndim != 2:
        raise ValueError("conditional_scores and full_scores must be 1D or 2D")
    if predictions.shape != scores.shape or predictions.shape[0] < 2:
        raise ValueError("conditional_scores and full_scores need matching (n >= 2, p)")
    if not np.all(np.isfinite(predictions)) or not np.all(np.isfinite(scores)):
        raise ValueError("conditional_scores and full_scores must be finite")
    if center:
        predictions = predictions - predictions.mean(axis=0, keepdims=True)
        scores = scores - scores.mean(axis=0, keepdims=True)
    cross = predictions.T @ scores / predictions.shape[0]
    return 0.5 * (cross + cross.T)


def variational_information_lower_bound(
    conditional_score_predictions: ArrayLike,
    full_scores: ArrayLike,
    *,
    center: bool = True,
) -> NDArray[np.float64]:
    """Return the held-out variational lower-bound matrix.

    For any function ``g(T)``,

    ``E[g s.T + s g.T - g g.T] = I_T - E[(E[s|T]-g)(...)T]``.

    Thus the population matrix is no larger than the true induced Fisher
    matrix in Loewner order.  Sampling noise can still make the estimate
    indefinite; callers must attach uncertainty rather than clipping it.
    """

    cross = induced_fisher_cross_moment(
        conditional_score_predictions, full_scores, center=center
    )
    prediction_information = induced_fisher_from_conditional_scores(
        conditional_score_predictions, center=center
    )
    return 2.0 * cross - prediction_information


def cross_fitted_conditional_scores(
    representation: ArrayLike,
    full_scores: ArrayLike,
    fit_predict: FitPredict,
    *,
    folds: int = 5,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Cross-fit any conditional-score regressor supplied by the caller."""

    features = np.asarray(representation, dtype=float)
    scores = np.asarray(full_scores, dtype=float)
    if features.ndim == 1:
        features = features[:, None]
    if scores.ndim == 1:
        scores = scores[:, None]
    if features.ndim != 2 or scores.ndim != 2:
        raise ValueError("representation and full_scores must be 1D or 2D arrays")
    if features.shape[0] != scores.shape[0]:
        raise ValueError("representation and full_scores need equal sample counts")
    if not np.all(np.isfinite(features)) or not np.all(np.isfinite(scores)):
        raise ValueError("representation and full_scores must be finite")
    n_samples = features.shape[0]
    if folds < 2 or folds > n_samples:
        raise ValueError("folds must be between 2 and the number of samples")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(n_samples)
    fold_indices = np.array_split(shuffled, folds)
    predictions = np.empty_like(scores, dtype=float)
    all_indices = np.arange(n_samples)
    for test_indices in fold_indices:
        training_mask = np.ones(n_samples, dtype=bool)
        training_mask[test_indices] = False
        train_indices = all_indices[training_mask]
        fold_predictions = np.asarray(
            fit_predict(
                features[train_indices], scores[train_indices], features[test_indices]
            ),
            dtype=float,
        )
        expected_shape = (test_indices.size, scores.shape[1])
        if fold_predictions.shape != expected_shape:
            raise ValueError(
                f"fit_predict returned {fold_predictions.shape}; expected {expected_shape}"
            )
        predictions[test_indices] = fold_predictions
    return predictions


def cross_fitted_linear_conditional_scores(
    representation: ArrayLike,
    full_scores: ArrayLike,
    *,
    folds: int = 5,
    seed: int = 0,
    ridge: float = 1e-8,
) -> NDArray[np.float64]:
    """Cross-fitted multivariate ridge regression convenience estimator.

    Linear regression is exact only when ``E[s|T]`` is linear in ``T``.
    Otherwise this measures information captured by the best fitted linear
    readout, a lower bound on the representation's induced information.
    """

    if ridge < 0.0:
        raise ValueError("ridge must be non-negative")

    def fit_predict(
        train_x: NDArray[np.float64],
        train_y: NDArray[np.float64],
        test_x: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        mean_x = train_x.mean(axis=0, keepdims=True)
        scale_x = train_x.std(axis=0, keepdims=True)
        scale_x = np.where(scale_x > 1e-12, scale_x, 1.0)
        standardized_train = (train_x - mean_x) / scale_x
        standardized_test = (test_x - mean_x) / scale_x
        design_train = np.column_stack((np.ones(train_x.shape[0]), standardized_train))
        design_test = np.column_stack((np.ones(test_x.shape[0]), standardized_test))
        penalty = np.eye(design_train.shape[1]) * ridge
        penalty[0, 0] = 0.0
        coefficients = np.linalg.pinv(
            design_train.T @ design_train + penalty, hermitian=True
        ) @ design_train.T @ train_y
        return design_test @ coefficients

    return cross_fitted_conditional_scores(
        representation,
        full_scores,
        fit_predict,
        folds=folds,
        seed=seed,
    )


@dataclass(frozen=True)
class InformationCertificate:
    """Local nuisance-adjusted information accounting for a representation."""

    full_fisher: NDArray[np.float64]
    induced_fisher: NDArray[np.float64]
    full_effective_information: float
    induced_effective_information: float
    fraction: float
    data_processing_violation: bool


@dataclass(frozen=True)
class ReplicatedCrossMomentSummary:
    """Uncertainty audit for independently replicated cross-moment matrices."""

    replicate_count: int
    cross_moment_mean: NDArray[np.float64]
    prediction_mean: NDArray[np.float64]
    mean_eigenvalues: NDArray[np.float64]
    full_effective_information: float
    induced_effective_information: float | None
    information_fraction: float | None
    bootstrap_valid_fraction: float
    bootstrap_invalid_count: int
    bootstrap_median: float | None
    bootstrap_lower_95: float | None
    bootstrap_upper_95: float | None
    relative_matrix_disagreement: float
    data_processing_violation: bool
    bootstrap_ceiling_compatible: bool | None


def replicated_cross_moment_summary(
    cross_moment_matrices: ArrayLike,
    prediction_matrices: ArrayLike,
    full_fisher: ArrayLike,
    *,
    target: int,
    nuisances: Sequence[int] = (),
    bootstrap_draws: int = 10_000,
    seed: int = 0,
) -> ReplicatedCrossMomentSummary:
    """Average independent certificates and bootstrap replicate uncertainty.

    Invalid bootstrap Schur complements remain explicit. Percentile intervals
    are conditional on valid resamples and therefore accompany, rather than
    replace, ``bootstrap_valid_fraction``.
    """

    cross = np.asarray(cross_moment_matrices, dtype=float)
    prediction = np.asarray(prediction_matrices, dtype=float)
    if cross.ndim != 3 or cross.shape[1] != cross.shape[2]:
        raise ValueError("cross_moment_matrices must have shape (r,p,p)")
    if prediction.shape != cross.shape:
        raise ValueError("prediction_matrices must match cross_moment_matrices")
    if cross.shape[0] < 2:
        raise ValueError("at least two independent replicates are required")
    if bootstrap_draws <= 0:
        raise ValueError("bootstrap_draws must be positive")
    if not np.all(np.isfinite(cross)) or not np.all(np.isfinite(prediction)):
        raise ValueError("replicated matrices must be finite")
    cross = 0.5 * (cross + np.swapaxes(cross, 1, 2))
    prediction = 0.5 * (prediction + np.swapaxes(prediction, 1, 2))
    full = _square_matrix(full_fisher, name="full_fisher")
    if full.shape != cross.shape[1:]:
        raise ValueError("full_fisher dimension does not match replicated matrices")

    cross_mean = cross.mean(axis=0)
    prediction_mean = prediction.mean(axis=0)
    full_effective = effective_information(
        full, target=target, nuisances=nuisances
    )
    try:
        induced = effective_information(
            cross_mean, target=target, nuisances=nuisances
        )
    except ValueError:
        induced = None

    rng = np.random.default_rng(seed)
    valid_values: list[float] = []
    invalid = 0
    replicate_count = cross.shape[0]
    for _ in range(bootstrap_draws):
        matrix = cross[
            rng.integers(0, replicate_count, size=replicate_count)
        ].mean(axis=0)
        try:
            valid_values.append(
                effective_information(matrix, target=target, nuisances=nuisances)
            )
        except ValueError:
            invalid += 1
    values = np.asarray(valid_values, dtype=float)
    denominator = float(np.linalg.norm(cross_mean))
    disagreement = float(
        np.linalg.norm(cross_mean - prediction_mean) / denominator
    ) if denominator > 0.0 else float("inf")
    return ReplicatedCrossMomentSummary(
        replicate_count=replicate_count,
        cross_moment_mean=cross_mean,
        prediction_mean=prediction_mean,
        mean_eigenvalues=np.linalg.eigvalsh(cross_mean),
        full_effective_information=full_effective,
        induced_effective_information=induced,
        information_fraction=None if induced is None else induced / full_effective,
        bootstrap_valid_fraction=float(values.size / bootstrap_draws),
        bootstrap_invalid_count=invalid,
        bootstrap_median=float(np.median(values)) if values.size else None,
        bootstrap_lower_95=float(np.quantile(values, 0.025)) if values.size else None,
        bootstrap_upper_95=float(np.quantile(values, 0.975)) if values.size else None,
        relative_matrix_disagreement=disagreement,
        data_processing_violation=bool(
            induced is not None and induced > full_effective
        ),
        bootstrap_ceiling_compatible=(
            None
            if not values.size
            else bool(np.quantile(values, 0.025) <= full_effective)
        ),
    )


def information_certificate(
    full_fisher: ArrayLike,
    conditional_scores: ArrayLike,
    *,
    target: int,
    nuisances: Sequence[int] = (),
    require_full_rank: bool = True,
    relative_tolerance: float = 0.0,
) -> InformationCertificate:
    """Construct a local information certificate from held-out score predictions.

    ``relative_tolerance`` acknowledges Monte Carlo/regression error when
    flagging data-processing violations.  The returned fraction is never
    clipped: values above one remain visible as leakage diagnostics.
    """

    if relative_tolerance < 0.0:
        raise ValueError("relative_tolerance must be non-negative")
    full = _square_matrix(full_fisher, name="full_fisher")
    induced = induced_fisher_from_conditional_scores(conditional_scores)
    if induced.shape != full.shape:
        raise ValueError("conditional score dimension does not match full_fisher")
    full_effective = effective_information(
        full,
        target=target,
        nuisances=nuisances,
        require_full_rank=require_full_rank,
    )
    if full_effective <= 0.0:
        raise ValueError("full effective information must be positive")
    induced_effective = effective_information(
        induced,
        target=target,
        nuisances=nuisances,
        require_full_rank=require_full_rank,
    )
    fraction = induced_effective / full_effective
    violation = induced_effective > full_effective * (1.0 + relative_tolerance)
    return InformationCertificate(
        full_fisher=full,
        induced_fisher=induced,
        full_effective_information=full_effective,
        induced_effective_information=induced_effective,
        fraction=fraction,
        data_processing_violation=bool(violation),
    )
