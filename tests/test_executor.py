from virtual_sdm_runner import ExperimentPlan, compile_experiment, run_experiment


def _plan() -> ExperimentPlan:
    return compile_experiment(
        {
            "study": {"title": "Executable GLM paper"},
            "occurrence": {"total_presences": 120, "total_absences": 140},
            "predictors": {"variables": ["BIO1", "BIO12", "elevation"]},
            "models": [{"algorithm": "GLM"}],
            "evaluation": {"cv_strategy": "5-fold CV"},
        },
        random_seed=11,
    )


def test_run_experiment_returns_valid_metrics() -> None:
    result = run_experiment(_plan())

    assert result.source_title == "Executable GLM paper"
    assert len(result.fitted_coefficients) == 3
    assert 0 <= result.metrics.auc <= 1
    assert -1 <= result.metrics.tss <= 1
    assert result.metrics.truth_correlation > 0
    assert result.unsupported_steps == []
    assert result.quality.grade in {"pass", "marginal", "fail"}
    assert 0 <= result.quality.score <= 1


def test_run_experiment_is_reproducible() -> None:
    first = run_experiment(_plan())
    second = run_experiment(_plan())

    assert first == second


def test_different_seeds_produce_different_results() -> None:
    extraction = {
        "study": {"title": "Seed sensitivity"},
        "occurrence": {"total_presences": 120, "total_absences": 140},
        "predictors": {"variables": ["BIO1", "BIO12", "elevation"]},
        "models": [{"algorithm": "GLM"}],
        "evaluation": {"cv_strategy": "5-fold CV"},
    }
    one = run_experiment(compile_experiment(extraction, random_seed=1))
    two = run_experiment(compile_experiment(extraction, random_seed=2))

    # Same plan shape, different randomness: the landscape, sampling, and fit all move.
    assert one.random_seed != two.random_seed
    assert one.fitted_coefficients != two.fitted_coefficients


def _random_forest_plan() -> ExperimentPlan:
    return compile_experiment(
        {
            "study": {"title": "Random forest paper"},
            "occurrence": {"total_presences": 120, "total_absences": 140},
            "predictors": {"variables": ["BIO1", "BIO12", "elevation"]},
            "models": [{"algorithm": "Random Forest"}],
            "evaluation": {"cv_strategy": "5-fold CV"},
        },
        random_seed=11,
    )


def test_run_random_forest_experiment() -> None:
    result = run_experiment(_random_forest_plan())

    assert result.model_algorithm == "random_forest"
    # Tree model exposes no signed coefficients, so those fields stay empty...
    assert result.fitted_coefficients == []
    assert result.fitted_intercept is None
    # ...and sign recovery is not applicable, but metric-based grading still runs.
    assert result.quality.sign_recovery is None
    assert result.quality.grade in {"pass", "marginal", "fail"}
    assert 0 <= result.metrics.auc <= 1


def _maxent_plan() -> ExperimentPlan:
    return compile_experiment(
        {
            "study": {"title": "MaxEnt paper"},
            "occurrence": {"total_presences": 200, "total_absences": 200},
            "predictors": {"variables": ["BIO1", "BIO12", "elevation"]},
            "models": [{"algorithm": "MaxEnt"}],
            "evaluation": {"cv_strategy": "5-fold CV"},
        },
        random_seed=3,
    )


def test_run_maxent_experiment() -> None:
    result = run_experiment(_maxent_plan())

    assert result.model_algorithm == "maxent"
    # MaxEnt fits an expanded feature basis, so it reports no predictor coefficients
    # and sign recovery is skipped; metric-based grading still applies.
    assert result.fitted_coefficients == []
    assert result.fitted_intercept is None
    assert result.quality.sign_recovery is None
    assert result.quality.grade in {"pass", "marginal", "fail"}
    assert result.metrics.truth_correlation > 0


def test_maxent_is_reproducible() -> None:
    assert run_experiment(_maxent_plan()) == run_experiment(_maxent_plan())


def _spatial_plan() -> ExperimentPlan:
    return compile_experiment(
        {
            "study": {"title": "Spatial block CV paper"},
            "occurrence": {"total_presences": 300, "total_absences": 300},
            "predictors": {"variables": ["BIO1", "BIO12", "elevation"]},
            "models": [{"algorithm": "GLM"}],
            "evaluation": {"cv_strategy": "spatial block 5-fold cross-validation"},
        },
        random_seed=5,
    )


def test_run_spatial_block_experiment() -> None:
    plan = _spatial_plan()
    assert plan.evaluation.cv_strategy == "spatial_block"

    result = run_experiment(plan)

    assert result.cv_strategy == "spatial_block"
    assert 0 <= result.metrics.auc <= 1
    assert -1 <= result.metrics.tss <= 1
    assert result.metrics.truth_correlation > 0


def test_spatial_block_is_reproducible() -> None:
    assert run_experiment(_spatial_plan()) == run_experiment(_spatial_plan())
