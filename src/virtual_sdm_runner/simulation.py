from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .models import ExperimentPlan

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class VirtualLandscape:
    predictors: FloatArray
    suitability: FloatArray


@dataclass(frozen=True)
class SampledObservations:
    features: FloatArray
    labels: IntArray


def _standardize(values: FloatArray) -> FloatArray:
    return (values - values.mean()) / values.std()


def generate_landscape(plan: ExperimentPlan) -> VirtualLandscape:
    """Create deterministic synthetic predictor layers and the known species truth."""
    config = plan.virtual_species
    rng = np.random.default_rng(plan.random_seed)
    x_axis = np.linspace(-1.0, 1.0, config.width)
    y_axis = np.linspace(-1.0, 1.0, config.height)
    x_grid, y_grid = np.meshgrid(x_axis, y_axis)
    bases = [
        x_grid,
        y_grid,
        np.sin(np.pi * x_grid) * np.cos(np.pi * y_grid),
        np.sqrt(x_grid**2 + y_grid**2),
    ]

    layers: list[FloatArray] = []
    for index in range(len(config.predictor_names)):
        base = bases[index % len(bases)]
        if index >= len(bases):
            base = base + rng.normal(0, 0.15, size=base.shape)
        layers.append(_standardize(np.asarray(base, dtype=np.float64)).ravel())

    predictors = np.column_stack(layers)
    linear_response = config.intercept + predictors @ np.asarray(config.coefficients)
    suitability = 1.0 / (1.0 + np.exp(-linear_response))
    return VirtualLandscape(predictors=predictors, suitability=suitability)


def sample_observations(plan: ExperimentPlan, landscape: VirtualLandscape) -> SampledObservations:
    """Sample unique presence and absence cells from the known suitability surface."""
    rng = np.random.default_rng(plan.random_seed + 1)
    presence_weights = landscape.suitability / landscape.suitability.sum()
    presence_indices = rng.choice(
        len(landscape.suitability),
        size=plan.sampling.n_presences,
        replace=False,
        p=presence_weights,
    )

    absence_weights = 1.0 - landscape.suitability
    absence_weights[presence_indices] = 0.0
    absence_weights /= absence_weights.sum()
    absence_indices = rng.choice(
        len(landscape.suitability),
        size=plan.sampling.n_absences,
        replace=False,
        p=absence_weights,
    )

    indices = np.concatenate([presence_indices, absence_indices])
    labels = np.concatenate(
        [
            np.ones(len(presence_indices), dtype=np.int64),
            np.zeros(len(absence_indices), dtype=np.int64),
        ]
    )
    return SampledObservations(features=landscape.predictors[indices], labels=labels)
