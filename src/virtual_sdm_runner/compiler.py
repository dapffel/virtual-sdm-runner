from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel

from .models import (
    Assumption,
    EvaluationConfig,
    ExperimentPlan,
    ModelConfig,
    SamplingConfig,
    UnsupportedStep,
    VirtualSpeciesConfig,
)

MAX_SAMPLES_PER_CLASS = 1_000

# Paper algorithm names (lowercased) mapped to the executable model they compile to.
ALGORITHM_ALIASES: dict[str, Literal["logistic_regression", "random_forest", "maxent"]] = {
    "glm": "logistic_regression",
    "logistic": "logistic_regression",
    "logistic regression": "logistic_regression",
    "rf": "random_forest",
    "random forest": "random_forest",
    "randomforest": "random_forest",
    "maxent": "maxent",
    "maxnet": "maxent",
    "maximum entropy": "maxent",
}

# Free-text markers that select the executable spatial-block CV scheme.
SPATIAL_BLOCK_CV_MARKERS = ("spatial", "block", "checkerboard")

# CV designs the executor still cannot reproduce (it downgrades these to random
# stratified k-fold). Checked before the spatial markers so that, e.g.,
# "environmental block" is flagged rather than treated as spatial.
UNSUPPORTED_CV_MARKERS: dict[str, str] = {
    "buffer": "buffered cross-validation",
    "environmental": "environmental-block cross-validation",
    "leave-one-out": "leave-one-out cross-validation",
    "jackknife": "jackknife cross-validation",
    "geographic": "geographic cross-validation",
}

# Occurrence designs the executor reproduces faithfully (it samples presence and
# absence cells from the known truth surface). Anything else is surfaced as a gap.
SUPPORTED_OCCURRENCE_DESIGNS = {"presence-absence", "presence/absence"}


def _as_mapping(value: BaseModel | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump()
    return value


def _section(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = data.get(name, {})
    return value if isinstance(value, Mapping) else {}


def _sample_count(value: Any, fallback: int, label: str, assumptions: list[Assumption]) -> int:
    if not isinstance(value, int) or value < 20:
        assumptions.append(
            Assumption(
                code="sample_count_default",
                message=f"Used {fallback} {label}; the paper did not provide a usable count.",
                field=label,
            )
        )
        return fallback
    if value > MAX_SAMPLES_PER_CLASS:
        assumptions.append(
            Assumption(
                code="sample_count_capped",
                message=(
                    f"Capped {label} at {MAX_SAMPLES_PER_CLASS} for the initial virtual "
                    f"experiment (paper value: {value})."
                ),
                field=label,
            )
        )
        return MAX_SAMPLES_PER_CLASS
    return value


def _cv_folds(value: Any, assumptions: list[Assumption]) -> int:
    if isinstance(value, str):
        match = re.search(r"\b(\d+)\s*[- ]?fold\b", value, flags=re.IGNORECASE)
        if match:
            return min(10, max(2, int(match.group(1))))
    assumptions.append(
        Assumption(
            code="cv_folds_default",
            message="Used 5-fold stratified cross-validation; no supported fold count was found.",
            field="evaluation.cv_strategy",
        )
    )
    return 5


def _cv_strategy(
    value: Any, unsupported: list[UnsupportedStep]
) -> Literal["random", "spatial_block"]:
    """Select the CV scheme from the paper's free-text strategy.

    Spatial/block designs are now executable; other non-random designs are still
    downgraded to random k-fold and recorded as a gap.
    """
    if not isinstance(value, str):
        return "random"
    lowered = value.lower()
    for marker, label in UNSUPPORTED_CV_MARKERS.items():
        if marker in lowered:
            unsupported.append(
                UnsupportedStep(
                    code="unsupported_cv_strategy",
                    message=(
                        f"{label} is not executable in this release; ran random stratified "
                        f"k-fold instead (paper: {value.strip()})."
                    ),
                    feature="cv_strategy",
                    paper_value=value.strip(),
                )
            )
            return "random"
    if any(marker in lowered for marker in SPATIAL_BLOCK_CV_MARKERS):
        return "spatial_block"
    return "random"


def _check_occurrence_design(
    occurrence: Mapping[str, Any], unsupported: list[UnsupportedStep]
) -> None:
    """Record a gap when the paper's occurrence design is not presence/absence."""
    value = occurrence.get("occurrence_type")
    if not isinstance(value, str) or not value.strip():
        return
    if value.strip().lower() in SUPPORTED_OCCURRENCE_DESIGNS:
        return
    unsupported.append(
        UnsupportedStep(
            code="unsupported_occurrence_design",
            message=(
                "Experiment is modeled as presence-absence sampled from known truth; "
                f"paper used: {value.strip()}."
            ),
            feature="occurrence_design",
            paper_value=value.strip(),
        )
    )


def _check_projection(results: Mapping[str, Any], unsupported: list[UnsupportedStep]) -> None:
    """Record a gap when the paper projected/transferred to another time or region."""
    names: list[str] = []
    scenarios = results.get("projected_scenarios")
    if isinstance(scenarios, list):
        for item in scenarios:
            if isinstance(item, Mapping):
                name = item.get("scenario_name")
                if isinstance(name, str) and name.strip():
                    names.append(name.strip())

    projected = results.get("projected_distribution")
    has_projection = bool(names) or (isinstance(projected, str) and bool(projected.strip()))
    if not has_projection:
        return
    unsupported.append(
        UnsupportedStep(
            code="unsupported_projection",
            message=(
                "Projection/transfer to another scenario is not executable in this release; "
                "fitted and evaluated on a single landscape."
            ),
            feature="projection",
            paper_value=", ".join(names) if names else None,
        )
    )


def _model_config(
    models: Any, assumptions: list[Assumption], unsupported: list[UnsupportedStep]
) -> ModelConfig:
    paper_algorithm: str | None = None
    if isinstance(models, list):
        for item in models:
            if not isinstance(item, Mapping):
                continue
            algorithm = item.get("algorithm")
            if isinstance(algorithm, str):
                paper_algorithm = algorithm
                internal = ALGORITHM_ALIASES.get(algorithm.strip().lower())
                if internal is not None:
                    return ModelConfig(algorithm=internal, paper_algorithm=algorithm)

    if paper_algorithm:
        unsupported.append(
            UnsupportedStep(
                code="unsupported_model_algorithm",
                message=f"Model algorithm is not executable in v0.1: {paper_algorithm}",
                feature="model_algorithm",
                paper_value=paper_algorithm,
            )
        )
        assumptions.append(
            Assumption(
                code="baseline_model",
                message="Used logistic regression as an explicit baseline model.",
                field="models",
            )
        )
    else:
        assumptions.append(
            Assumption(
                code="no_model_extracted",
                message="Used logistic regression because no model algorithm was extracted.",
                field="models",
            )
        )
    return ModelConfig(paper_algorithm=paper_algorithm)


def compile_experiment(
    extracted: BaseModel | Mapping[str, Any], *, random_seed: int = 42
) -> ExperimentPlan:
    """Compile lit-review output into the small, executable v1 experiment contract."""
    data = _as_mapping(extracted)
    requirements = data.get("requirements", data)
    if not isinstance(requirements, Mapping):
        raise ValueError("Expected lit-review requirements or a PipelineResult payload")

    assumptions: list[Assumption] = []
    unsupported: list[UnsupportedStep] = []
    study = _section(requirements, "study")
    occurrence = _section(requirements, "occurrence")
    predictors = _section(requirements, "predictors")
    evaluation = _section(requirements, "evaluation")
    results = _section(requirements, "results")

    title = study.get("title")
    source_title = title if isinstance(title, str) and title.strip() else "Untitled SDM study"

    raw_names = predictors.get("variables")
    predictor_names = (
        [name for name in raw_names if isinstance(name, str) and name.strip()]
        if isinstance(raw_names, list)
        else []
    )
    if not predictor_names:
        predictor_names = ["environment_1", "environment_2"]
        assumptions.append(
            Assumption(
                code="synthetic_predictors",
                message="Used two synthetic predictors because none were extracted.",
                field="predictors.variables",
            )
        )

    # The paper describes a fitted species, not virtual ground truth. Deterministic
    # alternating coefficients create that truth while keeping the assumption visible.
    coefficients = [((-1.0) ** index) / (index + 1) for index in range(len(predictor_names))]
    assumptions.append(
        Assumption(
            code="synthetic_coefficients",
            message="Used deterministic synthetic response coefficients for virtual truth.",
            field="virtual_species.coefficients",
        )
    )

    n_presences = _sample_count(occurrence.get("total_presences"), 200, "presences", assumptions)
    n_absences = _sample_count(
        occurrence.get("total_absences"), n_presences, "absences/background points", assumptions
    )

    cv_strategy = _cv_strategy(evaluation.get("cv_strategy"), unsupported)
    _check_occurrence_design(occurrence, unsupported)
    _check_projection(results, unsupported)

    return ExperimentPlan(
        source_title=source_title,
        virtual_species=VirtualSpeciesConfig(
            predictor_names=predictor_names,
            coefficients=coefficients,
        ),
        sampling=SamplingConfig(n_presences=n_presences, n_absences=n_absences),
        model=_model_config(requirements.get("models"), assumptions, unsupported),
        evaluation=EvaluationConfig(
            cv_folds=_cv_folds(evaluation.get("cv_strategy"), assumptions),
            cv_strategy=cv_strategy,
        ),
        assumptions=assumptions,
        unsupported_steps=unsupported,
        random_seed=random_seed,
    )
