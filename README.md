# virtual-sdm-runner

Compile structured methodology extracted by `lit-review` into a validated,
reproducible virtual-species experiment.

The first release deliberately supports one complete path:

```text
lit-review JSON
    -> ExperimentPlan
    -> synthetic environmental grid and known virtual-species truth
    -> presence/absence sampling
    -> logistic-regression SDM with stratified cross-validation
    -> metrics against observations and known truth
```

Unsupported paper methods are never silently executed. The compiler records them in
`unsupported_steps` and records every fallback in `assumptions`.

## Install

```bash
pip install -e ".[dev]"
pytest
```

## Python usage

```python
from virtual_sdm_runner import compile_experiment, run_experiment

# Accepts SDMRequirements, PipelineResult, or their model_dump()/JSON representation.
plan = compile_experiment(lit_review_output, random_seed=42)
result = run_experiment(plan)

print(result.metrics.auc)
print(result.metrics.truth_correlation)
print(result.assumptions)
print(result.unsupported_steps)
```

## CLI

```bash
virtual-sdm-runner compile extraction.json plan.json --seed 42
virtual-sdm-runner run plan.json result.json

# Or compile and run directly:
virtual-sdm-runner execute extraction.json result.json --seed 42
```

## Boundary with `lit-review`

The compiler accepts either the `SDMRequirements` object itself or the full
`PipelineResult` wrapper. It reads only the stable public fields it needs and ignores
additional fields, keeping this package independent of LLM and PDF dependencies.

`ExperimentPlan.schema_version` is the versioned execution contract. Future additions
such as raster inputs, spatial cross-validation, MaxEnt, sampling bias, and projections
should extend that contract only alongside an executable implementation and tests.
