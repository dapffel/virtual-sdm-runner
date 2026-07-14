from __future__ import annotations

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .ledger import RunLedger
from .models import ExperimentMetrics, ExperimentPlan, ExperimentResult
from .quality import compute_quality
from .simulation import generate_landscape, sample_observations


def _estimator(plan: ExperimentPlan) -> ClassifierMixin:
    if plan.model.algorithm == "random_forest":
        return RandomForestClassifier(
            n_estimators=plan.model.n_estimators,
            max_depth=plan.model.max_depth,
            random_state=plan.random_seed,
        )
    return LogisticRegression(
        C=plan.model.regularization_c,
        max_iter=plan.model.max_iterations,
        random_state=plan.random_seed,
    )


def _build_model(plan: ExperimentPlan) -> Pipeline:
    # Scaling is a no-op for the tree model but keeps one uniform pipeline shape.
    return Pipeline([("scale", StandardScaler()), ("model", _estimator(plan))])


def run_experiment(plan: ExperimentPlan, *, ledger: RunLedger | None = None) -> ExperimentResult:
    """Execute one reproducible virtual-species experiment from a validated plan.

    When a ``ledger`` is given, the result is appended to it so later runs can
    aggregate into a capability backlog; without one the call is pure.
    """
    landscape = generate_landscape(plan)
    observations = sample_observations(plan, landscape)
    cross_validation = StratifiedKFold(
        n_splits=plan.evaluation.cv_folds,
        shuffle=True,
        random_state=plan.random_seed,
    )
    model = _build_model(plan)
    probabilities = cross_val_predict(
        model,
        observations.features,
        observations.labels,
        cv=cross_validation,
        method="predict_proba",
    )[:, 1]
    predictions = (probabilities >= plan.evaluation.threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(observations.labels, predictions, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn))
    specificity = float(tn / (tn + fp))

    model.fit(observations.features, observations.labels)
    landscape_predictions = model.predict_proba(landscape.predictors)[:, 1]
    truth_correlation = float(np.corrcoef(landscape.suitability, landscape_predictions)[0, 1])
    fitted_model = model.named_steps["model"]
    if hasattr(fitted_model, "coef_"):
        fitted_coefficients = [float(value) for value in fitted_model.coef_[0]]
        fitted_intercept: float | None = float(fitted_model.intercept_[0])
    else:
        fitted_coefficients = []
        fitted_intercept = None

    metrics = ExperimentMetrics(
        auc=float(roc_auc_score(observations.labels, probabilities)),
        accuracy=float(accuracy_score(observations.labels, predictions)),
        sensitivity=sensitivity,
        specificity=specificity,
        tss=sensitivity + specificity - 1.0,
        truth_correlation=truth_correlation,
    )
    quality = compute_quality(plan.virtual_species.coefficients, fitted_coefficients, metrics)

    result = ExperimentResult(
        source_title=plan.source_title,
        model_algorithm=plan.model.algorithm,
        predictor_names=plan.virtual_species.predictor_names,
        n_presences=plan.sampling.n_presences,
        n_absences=plan.sampling.n_absences,
        fitted_intercept=fitted_intercept,
        fitted_coefficients=fitted_coefficients,
        metrics=metrics,
        quality=quality,
        random_seed=plan.random_seed,
        assumptions=plan.assumptions,
        unsupported_steps=plan.unsupported_steps,
    )
    if ledger is not None:
        ledger.record(result)
    return result
