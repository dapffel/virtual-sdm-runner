from virtual_sdm_runner import compile_experiment


def test_compile_lit_review_pipeline_result() -> None:
    extracted = {
        "requirements": {
            "study": {"title": "Cane toad SDM"},
            "occurrence": {"total_presences": 1183, "total_absences": None},
            "predictors": {"variables": ["BIO1", "BIO12", "elevation"]},
            "models": [{"algorithm": "MaxEnt"}],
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
    assert plan.model.paper_algorithm == "MaxEnt"
    assert len(plan.unsupported_steps) == 1
    step = plan.unsupported_steps[0]
    assert step.code == "unsupported_model_algorithm"
    assert step.feature == "model_algorithm"
    assert step.paper_value == "MaxEnt"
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


def test_compile_prefers_first_supported_over_unsupported() -> None:
    plan = compile_experiment(
        {
            "study": {"title": "Mixed methods"},
            "predictors": {"variables": ["BIO1"]},
            "models": [{"algorithm": "MaxEnt"}, {"algorithm": "RF"}],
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
