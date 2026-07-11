"""Stable public task API for the certified benchmark track."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .baselines import DESIGN
from .information import effective_information
from .minimax import LeCamFloor, raw_le_cam_floor
from .structured import (
    LogCorrectionParameters,
    fisher_information_design,
    kl_divergence_design,
    reference_wavenumber,
    sample_modes,
)
from .testbed import field_from_modes


@dataclass(frozen=True)
class ParameterPoint:
    alpha: float
    log_amplitude: float
    correction: float

    def to_model(self, *, omega: float) -> LogCorrectionParameters:
        return LogCorrectionParameters(
            alpha=self.alpha,
            log_amplitude=self.log_amplitude,
            correction=self.correction,
            omega=omega,
        )


@dataclass(frozen=True)
class ObservationBatch:
    point: ParameterPoint
    omega: float
    modes_by_size: Mapping[int, NDArray[np.complex128]]

    @property
    def sample_count(self) -> int:
        first = next(iter(self.modes_by_size.values()))
        return int(first.shape[0])

    def log_widths(self) -> NDArray[np.float64]:
        values = np.empty((self.sample_count, len(self.modes_by_size)))
        for column, (L, modes) in enumerate(self.modes_by_size.items()):
            width = 2.0 * np.sum(np.abs(modes) ** 2, axis=1) / L**2
            values[:, column] = np.log(width)
        return values

    def fields(self) -> Mapping[int, NDArray[np.float64]]:
        return {L: field_from_modes(modes, L) for L, modes in self.modes_by_size.items()}


@dataclass(frozen=True)
class BenchmarkTask:
    """One fixed-omega structured-ambiguity benchmark task."""

    name: str
    omega: float
    correction_bound: float
    alpha_interval: tuple[float, float] = (0.35, 0.65)
    log_amplitude_bound: float = float(np.log(10.0))
    design: tuple[int, ...] = DESIGN
    stress_test: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("task name must not be empty")
        if not 0.3 <= self.omega <= 2.5:
            raise ValueError("omega must lie in the declared [0.3,2.5] range")
        if self.correction_bound < 0.0:
            raise ValueError("correction_bound must be non-negative")
        if self.alpha_interval[0] >= self.alpha_interval[1]:
            raise ValueError("alpha_interval must be increasing")
        if self.log_amplitude_bound <= 0.0:
            raise ValueError("log_amplitude_bound must be positive")
        if not self.design:
            raise ValueError("design must not be empty")

    def validate_point(self, point: ParameterPoint) -> None:
        if not self.alpha_interval[0] <= point.alpha <= self.alpha_interval[1]:
            raise ValueError("alpha lies outside the task interval")
        if abs(point.log_amplitude) > self.log_amplitude_bound:
            raise ValueError("log amplitude lies outside the task bound")
        if abs(point.correction) > self.correction_bound:
            raise ValueError("correction lies outside the task bound")

    def sample(self, point: ParameterPoint, *, n: int, seed: int) -> ObservationBatch:
        self.validate_point(point)
        params = point.to_model(omega=self.omega)
        rng = np.random.default_rng(seed)
        k_ref = reference_wavenumber(self.design)
        modes = {
            int(L): sample_modes(L, params, rng, k_ref=k_ref, n=n)
            for L in self.design
        }
        return ObservationBatch(point=point, omega=self.omega, modes_by_size=modes)

    def fisher(self, point: ParameterPoint) -> NDArray[np.float64]:
        self.validate_point(point)
        return fisher_information_design(
            self.design, point.to_model(omega=self.omega)
        )[:3, :3]

    def effective_information(self, point: ParameterPoint) -> float:
        return effective_information(self.fisher(point), target=0, nuisances=(1, 2))

    def raw_kl(self, first: ParameterPoint, second: ParameterPoint) -> float:
        self.validate_point(first)
        self.validate_point(second)
        return kl_divergence_design(
            self.design,
            first.to_model(omega=self.omega),
            second.to_model(omega=self.omega),
        )

    def raw_floor(self, *, sample_replicates: int = 1) -> LeCamFloor:
        return raw_le_cam_floor(
            self.correction_bound,
            sample_replicates=sample_replicates,
            alpha_span=self.alpha_interval[1] - self.alpha_interval[0],
        )

    def metadata(self) -> dict:
        data = asdict(self)
        data.update(
            {
                "model": "logS=a0-(1+2alpha)log(k)+b(k/k_ref)^omega",
                "k_reference": reference_wavenumber(self.design),
                "parameter_names": ["alpha", "log_amplitude", "correction"],
                "omega_status": "fixed task coordinate",
                "global_summary_likelihood": "simulation-estimated, not analytic",
            }
        )
        return data


def standard_tasks() -> tuple[BenchmarkTask, ...]:
    """Return the frozen first-release task grid."""

    tasks = []
    for omega in (0.3, 0.5, 1.0, 1.5, 2.5):
        for bound in (0.0, 0.1, 0.25, 0.5, 1.0):
            tasks.append(
                BenchmarkTask(
                    name=f"fixed-omega-{omega:g}-B-{bound:g}",
                    omega=omega,
                    correction_bound=bound,
                    stress_test=bound >= 1.0,
                )
            )
    return tuple(tasks)


@dataclass(frozen=True)
class MetricRecord:
    task_name: str
    model_name: str
    ledger: Literal["local_information", "bayes_risk", "minimax_risk"]
    metric: str
    mean: float
    sem: float
    seeds: tuple[int, ...]
    certificate_status: Literal["exact", "estimated", "diagnostic"]
    notes: str = ""

    def __post_init__(self) -> None:
        if self.sem < 0.0:
            raise ValueError("SEM must be non-negative")
        if not self.seeds:
            raise ValueError("at least one seed is required")

    def to_dict(self) -> dict:
        return asdict(self)

