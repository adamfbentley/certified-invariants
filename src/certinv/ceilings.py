"""Exact local full-data and nuisance-adjusted information ceilings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .baselines import DESIGN
from .information import effective_information, efficient_score_coefficients
from .testbed import PARAMETER_NAMES, SpectralParameters, fisher_information_design
from .structured import (
    PARAMETER_NAMES as STRUCTURED_PARAMETER_NAMES,
    LogCorrectionParameters,
    fisher_information_design as structured_fisher_information_design,
)


@dataclass(frozen=True)
class LocalCeiling:
    parameter_names: tuple[str, ...]
    nuisance_names: tuple[str, ...]
    fisher: np.ndarray
    raw_target_information: float
    effective_target_information: float
    retained_fraction: float
    principal_angle_degrees: float
    efficient_score_coefficients: np.ndarray


@dataclass(frozen=True)
class StructuredLocalCeiling:
    """Exact fixed-omega ceiling for the positive log-spectrum benchmark."""

    parameter_names: tuple[str, ...]
    nuisance_names: tuple[str, ...]
    fisher: np.ndarray
    raw_target_information: float
    effective_target_information: float
    retained_fraction: float
    principal_angle_degrees: float
    efficient_score_coefficients: np.ndarray
    fisher_condition_number: float


def local_ceiling(
    params: SpectralParameters,
    *,
    nuisances: Sequence[str] = ("log_amplitude", "correction_ratio"),
    design: Sequence[int | float] = DESIGN,
    require_full_rank: bool = True,
) -> LocalCeiling:
    """Compute the exact local alpha ceiling in the declared clean chart."""

    unknown = set(nuisances) - set(PARAMETER_NAMES)
    if unknown:
        raise ValueError(f"unknown nuisance names: {sorted(unknown)}")
    if "alpha" in nuisances:
        raise ValueError("alpha cannot be a nuisance in an alpha ceiling")
    nuisance_indices = tuple(PARAMETER_NAMES.index(name) for name in nuisances)
    fisher = fisher_information_design(design, params)
    raw = float(fisher[0, 0])
    effective = effective_information(
        fisher,
        target=0,
        nuisances=nuisance_indices,
        require_full_rank=require_full_rank,
    )
    fraction = effective / raw
    angle = float(np.degrees(np.arcsin(np.sqrt(np.clip(fraction, 0.0, 1.0)))))
    coefficients = efficient_score_coefficients(
        fisher,
        target=0,
        nuisances=nuisance_indices,
        require_full_rank=require_full_rank,
    )
    return LocalCeiling(
        parameter_names=PARAMETER_NAMES,
        nuisance_names=tuple(nuisances),
        fisher=fisher,
        raw_target_information=raw,
        effective_target_information=effective,
        retained_fraction=fraction,
        principal_angle_degrees=angle,
        efficient_score_coefficients=coefficients,
    )


def structured_local_ceiling(
    params: LogCorrectionParameters,
    *,
    nuisances: Sequence[str] = ("log_amplitude", "correction"),
    design: Sequence[int | float] = DESIGN,
    require_full_rank: bool = True,
) -> StructuredLocalCeiling:
    """Compute the exact alpha ceiling in one regular fixed-omega task.

    ``omega`` labels the task and is not estimated.  This avoids the Davies
    boundary at zero correction and matches :class:`BenchmarkTask`.
    """

    parameter_names = STRUCTURED_PARAMETER_NAMES[:3]
    unknown = set(nuisances) - set(parameter_names)
    if unknown:
        raise ValueError(f"unknown nuisance names: {sorted(unknown)}")
    if "alpha" in nuisances:
        raise ValueError("alpha cannot be a nuisance in an alpha ceiling")
    nuisance_indices = tuple(parameter_names.index(name) for name in nuisances)
    fisher = structured_fisher_information_design(design, params)[:3, :3]
    raw = float(fisher[0, 0])
    effective = effective_information(
        fisher,
        target=0,
        nuisances=nuisance_indices,
        require_full_rank=require_full_rank,
    )
    fraction = effective / raw
    angle = float(np.degrees(np.arcsin(np.sqrt(np.clip(fraction, 0.0, 1.0)))))
    coefficients = efficient_score_coefficients(
        fisher,
        target=0,
        nuisances=nuisance_indices,
        require_full_rank=require_full_rank,
    )
    return StructuredLocalCeiling(
        parameter_names=parameter_names,
        nuisance_names=tuple(nuisances),
        fisher=fisher,
        raw_target_information=raw,
        effective_target_information=effective,
        retained_fraction=fraction,
        principal_angle_degrees=angle,
        efficient_score_coefficients=coefficients,
        fisher_condition_number=float(np.linalg.cond(fisher)),
    )
