from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FrozenModel(BaseModel):
    """Immutable configuration prevents a compiled plan changing during execution."""

    model_config = ConfigDict(frozen=True)


class VirtualSpeciesConfig(FrozenModel):
    width: int = Field(default=64, ge=16)
    height: int = Field(default=64, ge=16)
    predictor_names: list[str] = Field(min_length=1)
    coefficients: list[float] = Field(min_length=1)
    intercept: float = -0.5

    @model_validator(mode="after")
    def coefficients_match_predictors(self) -> VirtualSpeciesConfig:
        if len(self.coefficients) != len(self.predictor_names):
            raise ValueError("coefficients must match predictor_names")
        return self


class SamplingConfig(FrozenModel):
    n_presences: int = Field(default=200, ge=20)
    n_absences: int = Field(default=200, ge=20)


class ModelConfig(FrozenModel):
    algorithm: Literal["logistic_regression"] = "logistic_regression"
    paper_algorithm: str | None = None
    regularization_c: float = Field(default=1.0, gt=0)
    max_iterations: int = Field(default=1_000, ge=100)


class EvaluationConfig(FrozenModel):
    cv_folds: int = Field(default=5, ge=2, le=10)
    threshold: float = Field(default=0.5, ge=0, le=1)


class ExperimentPlan(FrozenModel):
    schema_version: Literal["1.0"] = "1.0"
    source_title: str
    virtual_species: VirtualSpeciesConfig
    sampling: SamplingConfig
    model: ModelConfig
    evaluation: EvaluationConfig
    assumptions: list[str] = Field(default_factory=list)
    unsupported_steps: list[str] = Field(default_factory=list)
    random_seed: int = 42

    @model_validator(mode="after")
    def sampling_fits_grid_and_folds(self) -> ExperimentPlan:
        cells = self.virtual_species.width * self.virtual_species.height
        samples = self.sampling.n_presences + self.sampling.n_absences
        if samples > cells:
            raise ValueError("presence and absence samples must fit the virtual grid")
        smallest_class = min(self.sampling.n_presences, self.sampling.n_absences)
        if self.evaluation.cv_folds > smallest_class:
            raise ValueError("cv_folds cannot exceed the smallest sample class")
        return self


class ExperimentMetrics(FrozenModel):
    auc: float = Field(ge=0, le=1)
    accuracy: float = Field(ge=0, le=1)
    sensitivity: float = Field(ge=0, le=1)
    specificity: float = Field(ge=0, le=1)
    tss: float = Field(ge=-1, le=1)
    truth_correlation: float = Field(ge=-1, le=1)


class ExperimentResult(FrozenModel):
    schema_version: Literal["1.0"] = "1.0"
    source_title: str
    model_algorithm: str
    predictor_names: list[str]
    n_presences: int
    n_absences: int
    fitted_intercept: float
    fitted_coefficients: list[float]
    metrics: ExperimentMetrics
    random_seed: int
    assumptions: list[str] = Field(default_factory=list)
    unsupported_steps: list[str] = Field(default_factory=list)
