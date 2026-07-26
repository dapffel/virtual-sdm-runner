from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FrozenModel(BaseModel):
    """Immutable configuration prevents a compiled plan changing during execution."""

    model_config = ConfigDict(frozen=True)


class Assumption(FrozenModel):
    """A compiler fallback made visible. ``code`` is a stable slug so identical
    fallbacks across runs aggregate together in the learning report."""

    code: str
    message: str
    field: str | None = None


class UnsupportedStep(FrozenModel):
    """A paper method the executable contract cannot yet run. ``feature`` and
    ``code`` are stable so a capability backlog can be ranked across runs."""

    code: str
    message: str
    feature: str
    paper_value: str | None = None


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
    algorithm: Literal["logistic_regression", "random_forest", "maxent"] = "logistic_regression"
    paper_algorithm: str | None = None
    # Logistic regression hyperparameters.
    regularization_c: float = Field(default=1.0, gt=0)
    max_iterations: int = Field(default=1_000, ge=100)
    # Random forest hyperparameters.
    n_estimators: int = Field(default=300, ge=10)
    max_depth: int | None = Field(default=None, ge=1)
    # MaxEnt hyperparameters (maxnet-style penalized logistic regression).
    maxent_regularization: float = Field(default=1.0, gt=0)
    maxent_quadratic: bool = True


class EvaluationConfig(FrozenModel):
    cv_folds: int = Field(default=5, ge=2, le=10)
    threshold: float = Field(default=0.5, ge=0, le=1)
    cv_strategy: Literal["random", "spatial_block"] = "random"
    # Blocks per grid axis for spatial CV; folds are assembled from whole blocks.
    n_blocks_per_axis: int = Field(default=8, ge=2, le=32)


class ExperimentPlan(FrozenModel):
    schema_version: Literal["1.0", "1.1", "1.2"] = "1.2"
    source_title: str
    virtual_species: VirtualSpeciesConfig
    sampling: SamplingConfig
    model: ModelConfig
    evaluation: EvaluationConfig
    assumptions: list[Assumption] = Field(default_factory=list)
    unsupported_steps: list[UnsupportedStep] = Field(default_factory=list)
    random_seed: int = 42

    @model_validator(mode="after")
    def sampling_fits_grid(self) -> ExperimentPlan:
        cells = self.virtual_species.width * self.virtual_species.height
        samples = self.sampling.n_presences + self.sampling.n_absences
        if samples > cells:
            raise ValueError("presence and absence samples must fit the virtual grid")
        return self


class ExperimentMetrics(FrozenModel):
    auc: float = Field(ge=0, le=1)
    accuracy: float = Field(ge=0, le=1)
    sensitivity: float = Field(ge=0, le=1)
    specificity: float = Field(ge=0, le=1)
    tss: float = Field(ge=-1, le=1)
    truth_correlation: float = Field(ge=-1, le=1)


class QualityScore(FrozenModel):
    """A self-assessment of one run against the *known* virtual truth. Turns raw
    metrics into a pass/marginal/fail verdict with human-readable reasons."""

    grade: Literal["pass", "marginal", "fail"]
    score: float = Field(ge=0, le=1)
    # None when the fitted model has no signed coefficients (e.g. random forest).
    sign_recovery: float | None = Field(default=None, ge=0, le=1)
    reasons: list[str] = Field(default_factory=list)


class ExperimentResult(FrozenModel):
    schema_version: Literal["1.0", "1.1", "1.2"] = "1.2"
    source_title: str
    model_algorithm: str
    cv_strategy: str = "random"
    predictor_names: list[str]
    n_presences: int
    n_absences: int
    # None/empty for coefficient-free models such as random forest.
    fitted_intercept: float | None = None
    fitted_coefficients: list[float] = Field(default_factory=list)
    metrics: ExperimentMetrics
    quality: QualityScore
    random_seed: int
    assumptions: list[Assumption] = Field(default_factory=list)
    unsupported_steps: list[UnsupportedStep] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Run ledger & learning loop
# ---------------------------------------------------------------------------


class RunRecord(FrozenModel):
    """One persisted run. The ledger appends one of these per experiment so that
    later aggregation can learn which methods to make executable next."""

    timestamp: str
    schema_version: str
    source_title: str
    signature: str
    model_algorithm: str
    quality_grade: str
    quality_score: float
    metrics: ExperimentMetrics
    assumptions: list[Assumption] = Field(default_factory=list)
    unsupported_steps: list[UnsupportedStep] = Field(default_factory=list)


class CapabilityGap(FrozenModel):
    """A paper method that repeatedly could not be executed — a ranked backlog
    item for extending the executable contract."""

    code: str
    feature: str
    count: int
    example_paper_values: list[str] = Field(default_factory=list)


class AssumptionFrequency(FrozenModel):
    """How often a given compiler fallback fired — where the contract guesses most."""

    code: str
    count: int
    example_message: str


class LearningReport(FrozenModel):
    """Aggregate of the run ledger: a data-driven roadmap for what to build next."""

    num_runs: int
    num_papers: int
    grade_breakdown: dict[str, int] = Field(default_factory=dict)
    capability_gaps: list[CapabilityGap] = Field(default_factory=list)
    frequent_assumptions: list[AssumptionFrequency] = Field(default_factory=list)
