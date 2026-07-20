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
