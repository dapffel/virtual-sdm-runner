"""Grade one run against the *known* virtual-species truth.

Unlike a real SDM, a virtual experiment knows the true response it generated, so
a run can judge itself: did the fitted model recover the sign of every true
coefficient, and did its predictions track the true suitability surface? This
turns the raw metrics into a ``pass``/``marginal``/``fail`` verdict with reasons,
which the ledger then aggregates across runs.
"""

from __future__ import annotations

from typing import Literal

from .models import ExperimentMetrics, QualityScore

# Marginal boundaries: below these a run is flagged with a reason.
MIN_TRUTH_CORRELATION = 0.6
MIN_AUC = 0.7
MIN_TSS = 0.4

# Fail boundaries: below any of these the run is not trustworthy at all.
FAIL_SIGN_RECOVERY = 0.5
FAIL_TRUTH_CORRELATION = 0.3
FAIL_AUC = 0.6


def compute_quality(
    true_coefficients: list[float],
    fitted_coefficients: list[float],
    metrics: ExperimentMetrics,
) -> QualityScore:
    """Judge a run against known truth, returning a graded, reasoned score.

    Coefficient sign recovery is only meaningful when the fitted model exposes
    signed coefficients. For coefficient-free models (e.g. random forest) it is
    skipped entirely — ``sign_recovery`` is ``None`` and grading rests on the
    metric floors alone, so such a model is neither rewarded nor penalized for a
    signal it cannot produce.
    """
    reasons: list[str] = []

    components = [
        max(0.0, metrics.truth_correlation),
        metrics.auc,
        (metrics.tss + 1.0) / 2.0,
    ]

    sign_recovery: float | None = None
    if fitted_coefficients:
        pairs = list(zip(true_coefficients, fitted_coefficients))
        signs_matched = sum(1 for true, fitted in pairs if (true >= 0) == (fitted >= 0))
        sign_recovery = signs_matched / len(pairs) if pairs else 0.0
        if sign_recovery < 1.0:
            reasons.append(f"recovered {signs_matched}/{len(pairs)} coefficient signs")
        components.append(sign_recovery)

    if metrics.truth_correlation < MIN_TRUTH_CORRELATION:
        reasons.append(
            f"truth correlation {metrics.truth_correlation:.2f} below {MIN_TRUTH_CORRELATION}"
        )
    if metrics.auc < MIN_AUC:
        reasons.append(f"AUC {metrics.auc:.2f} below {MIN_AUC}")
    if metrics.tss < MIN_TSS:
        reasons.append(f"TSS {metrics.tss:.2f} below {MIN_TSS}")

    score = sum(components) / len(components)

    grade: Literal["pass", "marginal", "fail"]
    if (
        (sign_recovery is not None and sign_recovery < FAIL_SIGN_RECOVERY)
        or metrics.truth_correlation < FAIL_TRUTH_CORRELATION
        or metrics.auc < FAIL_AUC
    ):
        grade = "fail"
    elif reasons:
        grade = "marginal"
    else:
        grade = "pass"

    return QualityScore(
        grade=grade,
        score=score,
        sign_recovery=sign_recovery,
        reasons=reasons,
    )
