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
