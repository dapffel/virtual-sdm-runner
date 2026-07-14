import pytest
from pydantic import ValidationError

from virtual_sdm_runner import (
    EvaluationConfig,
    ExperimentPlan,
    ModelConfig,
    SamplingConfig,
    VirtualSpeciesConfig,
)


def _species(n: int = 2, **overrides: object) -> VirtualSpeciesConfig:
    kwargs: dict[str, object] = {
        "predictor_names": [f"v{i}" for i in range(n)],
        "coefficients": [0.5] * n,
    }
    kwargs.update(overrides)
    return VirtualSpeciesConfig(**kwargs)  # type: ignore[arg-type]


def _plan(**overrides: object) -> ExperimentPlan:
    kwargs: dict[str, object] = {
        "source_title": "t",
        "virtual_species": _species(),
        "sampling": SamplingConfig(n_presences=100, n_absences=100),
        "model": ModelConfig(),
        "evaluation": EvaluationConfig(cv_folds=5),
    }
    kwargs.update(overrides)
    return ExperimentPlan(**kwargs)  # type: ignore[arg-type]


# --- VirtualSpeciesConfig -------------------------------------------------


def test_coefficients_must_match_predictor_count() -> None:
    with pytest.raises(ValidationError, match="coefficients must match predictor_names"):
        VirtualSpeciesConfig(predictor_names=["a", "b"], coefficients=[0.5])


def test_matching_coefficients_are_valid() -> None:
    species = _species(3)
    assert len(species.coefficients) == len(species.predictor_names) == 3


def test_grid_dimensions_have_a_floor() -> None:
    with pytest.raises(ValidationError):
        _species(width=8)


def test_predictor_names_cannot_be_empty() -> None:
    with pytest.raises(ValidationError):
        VirtualSpeciesConfig(predictor_names=[], coefficients=[])


# --- ExperimentPlan cross-field invariants --------------------------------


def test_samples_must_fit_the_grid() -> None:
    # A 16x16 grid holds 256 cells; 200 + 200 samples cannot fit.
    with pytest.raises(ValidationError, match="must fit the virtual grid"):
        _plan(
            virtual_species=_species(width=16, height=16),
            sampling=SamplingConfig(n_presences=200, n_absences=200),
        )


def test_samples_exactly_filling_the_grid_are_valid() -> None:
    plan = _plan(
        virtual_species=_species(width=16, height=16),
        sampling=SamplingConfig(n_presences=128, n_absences=128),
    )
    assert plan.sampling.n_presences + plan.sampling.n_absences == 16 * 16


def test_default_plan_is_valid() -> None:
    plan = _plan()
    assert plan.schema_version == "1.1"


def test_plan_accepts_legacy_schema_version() -> None:
    plan = _plan(schema_version="1.0")
    assert plan.schema_version == "1.0"
