from virtual_sdm_runner import ExperimentMetrics, compute_quality


def _metrics(**overrides: float) -> ExperimentMetrics:
    values = {
        "auc": 0.95,
        "accuracy": 0.9,
        "sensitivity": 0.9,
        "specificity": 0.9,
        "tss": 0.8,
        "truth_correlation": 0.9,
    }
    values.update(overrides)
    return ExperimentMetrics(**values)


def test_full_recovery_passes() -> None:
    quality = compute_quality([1.0, -0.5], [2.0, -0.3], _metrics())

    assert quality.grade == "pass"
    assert quality.sign_recovery == 1.0
    assert quality.reasons == []


def test_flipped_sign_and_low_metrics_fail() -> None:
    quality = compute_quality(
        [1.0, -0.5], [-2.0, -0.3], _metrics(auc=0.55, truth_correlation=0.1, tss=0.05)
    )

    assert quality.grade == "fail"
    assert quality.sign_recovery == 0.5
    assert quality.reasons


def test_marginal_between_pass_and_fail() -> None:
    # Signs recovered and metrics above fail floors but below pass floors.
    quality = compute_quality([1.0, -0.5], [0.8, -0.2], _metrics(auc=0.65, truth_correlation=0.5))

    assert quality.grade == "marginal"
    assert quality.reasons
