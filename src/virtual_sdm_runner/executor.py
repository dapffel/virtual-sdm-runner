from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .models import ExperimentMetrics, ExperimentPlan, ExperimentResult
from .simulation import generate_landscape, sample_observations


def _build_model(plan: ExperimentPlan) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=plan.model.regularization_c,
                    max_iter=plan.model.max_iterations,
                    random_state=plan.random_seed,
                ),
            ),
        ]
    )


def run_experiment(plan: ExperimentPlan) -> ExperimentResult:
    """Execute one reproducible virtual-species experiment from a validated plan."""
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

    return ExperimentResult(
        source_title=plan.source_title,
        model_algorithm=plan.model.algorithm,
        predictor_names=plan.virtual_species.predictor_names,
        n_presences=plan.sampling.n_presences,
        n_absences=plan.sampling.n_absences,
        fitted_intercept=float(fitted_model.intercept_[0]),
        fitted_coefficients=[float(value) for value in fitted_model.coef_[0]],
        metrics=ExperimentMetrics(
            auc=float(roc_auc_score(observations.labels, probabilities)),
            accuracy=float(accuracy_score(observations.labels, predictions)),
            sensitivity=sensitivity,
            specificity=specificity,
            tss=sensitivity + specificity - 1.0,
            truth_correlation=truth_correlation,
        ),
        random_seed=plan.random_seed,
        assumptions=plan.assumptions,
        unsupported_steps=plan.unsupported_steps,
    )
