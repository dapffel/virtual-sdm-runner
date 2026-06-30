from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from .models import (
    EvaluationConfig,
    ExperimentPlan,
    ModelConfig,
    SamplingConfig,
    VirtualSpeciesConfig,
)

MAX_SAMPLES_PER_CLASS = 1_000
SUPPORTED_ALGORITHM_NAMES = {"glm", "logistic", "logistic regression"}


def _as_mapping(value: BaseModel | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump()
    return value


def _section(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = data.get(name, {})
    return value if isinstance(value, Mapping) else {}


def _sample_count(value: Any, fallback: int, label: str, assumptions: list[str]) -> int:
    if not isinstance(value, int) or value < 20:
        assumptions.append(f"Used {fallback} {label}; the paper did not provide a usable count.")
        return fallback
    if value > MAX_SAMPLES_PER_CLASS:
        assumptions.append(
            f"Capped {label} at {MAX_SAMPLES_PER_CLASS} for the initial virtual experiment "
            f"(paper value: {value})."
        )
        return MAX_SAMPLES_PER_CLASS
    return value


def _cv_folds(value: Any, assumptions: list[str]) -> int:
    if isinstance(value, str):
        match = re.search(r"\b(\d+)\s*[- ]?fold\b", value, flags=re.IGNORECASE)
        if match:
            return min(10, max(2, int(match.group(1))))
    assumptions.append(
        "Used 5-fold stratified cross-validation; no supported fold count was found."
    )
    return 5


def _model_config(models: Any, assumptions: list[str], unsupported: list[str]) -> ModelConfig:
    paper_algorithm: str | None = None
    if isinstance(models, list):
        for item in models:
            if not isinstance(item, Mapping):
                continue
            algorithm = item.get("algorithm")
            if isinstance(algorithm, str):
                paper_algorithm = algorithm
                if algorithm.strip().lower() in SUPPORTED_ALGORITHM_NAMES:
                    return ModelConfig(paper_algorithm=algorithm)

    if paper_algorithm:
        unsupported.append(f"Model algorithm is not executable in v0.1: {paper_algorithm}")
        assumptions.append("Used logistic regression as an explicit baseline model.")
    else:
        assumptions.append("Used logistic regression because no model algorithm was extracted.")
    return ModelConfig(paper_algorithm=paper_algorithm)


def compile_experiment(
    extracted: BaseModel | Mapping[str, Any], *, random_seed: int = 42
) -> ExperimentPlan:
    """Compile lit-review output into the small, executable v1 experiment contract."""
    data = _as_mapping(extracted)
    requirements = data.get("requirements", data)
    if not isinstance(requirements, Mapping):
        raise ValueError("Expected lit-review requirements or a PipelineResult payload")

    assumptions: list[str] = []
    unsupported: list[str] = []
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
        assumptions.append("Used two synthetic predictors because none were extracted.")

    # The paper describes a fitted species, not virtual ground truth. Deterministic
    # alternating coefficients create that truth while keeping the assumption visible.
    coefficients = [((-1.0) ** index) / (index + 1) for index in range(len(predictor_names))]
    assumptions.append("Used deterministic synthetic response coefficients for virtual truth.")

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
