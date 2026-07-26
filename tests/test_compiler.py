from virtual_sdm_runner import compile_experiment


def test_compile_lit_review_pipeline_result() -> None:
    extracted = {
        "requirements": {
            "study": {"title": "Cane toad SDM"},
            "occurrence": {"total_presences": 1183, "total_absences": None},
            "predictors": {"variables": ["BIO1", "BIO12", "elevation"]},
            "models": [{"algorithm": "BRT"}],
            "evaluation": {"cv_strategy": "10-fold cross-validation"},
        }
    }

    plan = compile_experiment(extracted, random_seed=7)

    assert plan.source_title == "Cane toad SDM"
    assert plan.virtual_species.predictor_names == ["BIO1", "BIO12", "elevation"]
    assert plan.sampling.n_presences == 1_000
    assert plan.sampling.n_absences == 1_000
    assert plan.evaluation.cv_folds == 10
    assert plan.model.algorithm == "logistic_regression"
    assert plan.model.paper_algorithm == "BRT"
    assert len(plan.unsupported_steps) == 1
    step = plan.unsupported_steps[0]
    assert step.code == "unsupported_model_algorithm"
    assert step.feature == "model_algorithm"
    assert step.paper_value == "BRT"
    assert plan.random_seed == 7


def test_compile_routes_random_forest_to_executable() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "RF paper"},
            "predictors": {"variables": ["BIO1", "BIO12"]},
            "models": [{"algorithm": "Random Forest"}],
        }
    )

    assert plan.model.algorithm == "random_forest"
    assert plan.model.paper_algorithm == "Random Forest"
    assert plan.unsupported_steps == []


def test_compile_routes_maxent_to_executable() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "MaxEnt paper"},
            "predictors": {"variables": ["BIO1", "BIO12"]},
            "models": [{"algorithm": "MaxEnt"}],
        }
    )

    assert plan.model.algorithm == "maxent"
    assert plan.model.paper_algorithm == "MaxEnt"
    assert plan.unsupported_steps == []


def test_compile_prefers_first_supported_over_unsupported() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "Mixed methods"},
            "predictors": {"variables": ["BIO1"]},
            "models": [{"algorithm": "BRT"}, {"algorithm": "RF"}],
        }
    )

    assert plan.model.algorithm == "random_forest"
    assert plan.unsupported_steps == []


def _codes(steps: list) -> set:
    return {step.code for step in steps}


def test_spatial_cv_is_executable() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "Spatial CV paper"},
            "predictors": {"variables": ["BIO1"]},
            "models": [{"algorithm": "GLM"}],
            "evaluation": {"cv_strategy": "spatial block 4-fold cross-validation"},
        }
    )

    # Spatial block CV now compiles to an executable strategy, not a gap; folds honored.
    assert plan.evaluation.cv_strategy == "spatial_block"
    assert plan.evaluation.cv_folds == 4
    assert "unsupported_cv_strategy" not in _codes(plan.unsupported_steps)


def test_environmental_block_cv_recorded_as_unsupported() -> None:
    # "environmental block" contains "block" but is not spatial — must stay a gap.
    plan = compile_experiment(
        {
            "study": {"title": "Env-block CV paper"},
            "predictors": {"variables": ["BIO1"]},
            "models": [{"algorithm": "GLM"}],
            "evaluation": {"cv_strategy": "environmental block cross-validation"},
        }
    )

    assert plan.evaluation.cv_strategy == "random"
    step = next(s for s in plan.unsupported_steps if s.code == "unsupported_cv_strategy")
    assert step.feature == "cv_strategy"


def test_random_cv_is_not_flagged() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "Plain CV"},
            "predictors": {"variables": ["BIO1"]},
            "models": [{"algorithm": "GLM"}],
            "evaluation": {"cv_strategy": "10-fold cross-validation"},
        }
    )
    assert plan.evaluation.cv_strategy == "random"
    assert "unsupported_cv_strategy" not in _codes(plan.unsupported_steps)


def test_presence_only_design_recorded_as_unsupported() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "Presence-only paper"},
            "predictors": {"variables": ["BIO1"]},
            "models": [{"algorithm": "MaxEnt"}],
            "occurrence": {"occurrence_type": "presence-only", "total_presences": 500},
        }
    )
    step = next(s for s in plan.unsupported_steps if s.code == "unsupported_occurrence_design")
    assert step.paper_value == "presence-only"


def test_presence_absence_design_is_not_flagged() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "PA paper"},
            "predictors": {"variables": ["BIO1"]},
            "models": [{"algorithm": "GLM"}],
            "occurrence": {"occurrence_type": "presence-absence"},
        }
    )
    assert "unsupported_occurrence_design" not in _codes(plan.unsupported_steps)


def test_projection_recorded_as_unsupported() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "Future projection paper"},
            "predictors": {"variables": ["BIO1"]},
            "models": [{"algorithm": "GLM"}],
            "results": {
                "projected_scenarios": [
                    {"scenario_name": "SSP5-8.5 2070"},
                    {"scenario_name": "RCP4.5 2050"},
                ]
            },
        }
    )
    step = next(s for s in plan.unsupported_steps if s.code == "unsupported_projection")
    assert step.paper_value == "SSP5-8.5 2070, RCP4.5 2050"


def test_no_projection_is_not_flagged() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "Current-only paper"},
            "predictors": {"variables": ["BIO1"]},
            "models": [{"algorithm": "GLM"}],
            "results": {"current_distribution": "widespread in lowlands"},
        }
    )
    assert "unsupported_projection" not in _codes(plan.unsupported_steps)


def test_compile_minimal_requirements_records_defaults() -> None:
    plan = compile_experiment({"study": {"title": "Sparse paper"}})

    assert plan.virtual_species.predictor_names == ["environment_1", "environment_2"]
    assert plan.sampling.n_presences == 200
    assert plan.sampling.n_absences == 200
    codes = {assumption.code for assumption in plan.assumptions}
    assert "synthetic_predictors" in codes
    assert "no_model_extracted" in codes


def test_sample_counts_are_capped() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "Huge dataset"},
            "predictors": {"variables": ["BIO1"]},
            "occurrence": {"total_presences": 50_000, "total_absences": 40_000},
        }
    )

    assert plan.sampling.n_presences == 1_000
    assert plan.sampling.n_absences == 1_000
    assert "sample_count_capped" in {a.code for a in plan.assumptions}


def test_below_minimum_sample_count_falls_back_to_default() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "Tiny dataset"},
            "predictors": {"variables": ["BIO1"]},
            "occurrence": {"total_presences": 5, "total_absences": 300},
        }
    )

    assert plan.sampling.n_presences == 200
    assert plan.sampling.n_absences == 300
    assert "sample_count_default" in {a.code for a in plan.assumptions}


def test_cv_folds_parsed_from_free_text_and_clamped() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "Folds"},
            "predictors": {"variables": ["BIO1"]},
            "evaluation": {"cv_strategy": "repeated 3-fold cross-validation"},
        }
    )
    assert plan.evaluation.cv_folds == 3

    clamped = compile_experiment(
        {
            "study": {"title": "Too many folds"},
            "predictors": {"variables": ["BIO1"]},
            "evaluation": {"cv_strategy": "20-fold"},
        }
    )
    assert clamped.evaluation.cv_folds == 10
