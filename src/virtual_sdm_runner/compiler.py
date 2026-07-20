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

    return ExperimentPlan(
        source_title=source_title,
        virtual_species=VirtualSpeciesConfig(
            predictor_names=predictor_names,
            coefficients=coefficients,
        ),
        sampling=SamplingConfig(n_presences=n_presences, n_absences=n_absences),
        model=_model_config(requirements.get("models"), assumptions, unsupported),
        evaluation=EvaluationConfig(cv_folds=_cv_folds(evaluation.get("cv_strategy"), assumptions)),
        assumptions=assumptions,
        unsupported_steps=unsupported,
        random_seed=random_seed,
    )
