# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Install

```bash
pip install -e ".[dev]"      # editable install with dev tools (pytest, black, isort, mypy)
```

## Development Commands

```bash
pytest                                    # run all tests
pytest tests/test_executor.py::test_name  # run a single test
black .                                   # format
isort .                                   # sort imports
mypy src/                                 # type check
```

Keep the `black`/`isort`/`mypy`/`pytest` baseline clean; every commit should pass all four.

## Architecture

Compile SDM methodology extracted by `lit-review` into a validated, reproducible
**virtual-species** experiment, then execute it. Because the species is synthetic, the
true response is known, so a run can grade itself against ground truth.

The package is a two-stage pipeline split at a stable boundary:

```
lit-review JSON  --compile-->  ExperimentPlan  --run-->  ExperimentResult
```

- **compile** (`compile_experiment`) is a pure transform: it reads only stable public
  fields from the extraction and never executes an unsupported method. Every fallback is
  recorded as a typed `Assumption`; every method it cannot run is a typed `UnsupportedStep`.
  Unsupported detection spans the model algorithm, CV design, the occurrence design (non
  presence-absence), and projection/transfer, so the learning loop's backlog is not blind to
  anything but model choice. Spatial/block CV now compiles to the executable `spatial_block`
  strategy; only other non-random CV designs remain flagged as gaps.
- **run** (`run_experiment`) generates the synthetic landscape and known truth, samples
  presences/absences, fits the model with random or spatial-block cross-validation, scores metrics
  against both the observations and the known truth, and grades the run.

### The execution contract

`ExperimentPlan.schema_version` is the versioned contract between the two stages (currently
`"1.1"`; `"1.0"` plans still load). **Only extend it alongside an executable implementation
and tests** — never add a plan field the executor ignores. Executable model algorithms are
logistic regression, random forest, and a maxnet-style MaxEnt (penalized logistic regression
over expanded feature classes); anything else compiles to an `UnsupportedStep`.

### Quality gate

`compute_quality` turns raw metrics into a `pass`/`marginal`/`fail` `QualityScore` with
reasons, using the known truth: coefficient **sign recovery** (skipped, `sign_recovery=None`,
for models without predictor-aligned coefficients — random forest and MaxEnt) plus floors on
`truth_correlation`, `auc`, and `tss`.

### Learning loop

Runs are stateless by default. An optional `RunLedger` appends one `RunRecord` per run to a
JSONL log; `learn_from_runs` aggregates the log into a `LearningReport` whose
`capability_gaps` rank the unsupported paper methods by how many papers hit them — the
data-driven backlog for what to make executable next. Entirely opt-in: no ledger, no writes,
and `run_experiment` stays a pure function.

### Modules (`src/virtual_sdm_runner/`)

- **`models.py`** — all Pydantic v2 models, frozen (immutable). The plan contract
  (`VirtualSpeciesConfig`, `SamplingConfig`, `ModelConfig`, `EvaluationConfig`,
  `ExperimentPlan`), the result (`ExperimentResult`, `ExperimentMetrics`, `QualityScore`),
  the typed `Assumption`/`UnsupportedStep`, and the ledger models (`RunRecord`,
  `CapabilityGap`, `AssumptionFrequency`, `LearningReport`). Cross-field invariants live in
  `@model_validator`s here.
- **`compiler.py`** — `compile_experiment` (accepts `SDMRequirements`, `PipelineResult`, or
  their dict/JSON form). `ALGORITHM_ALIASES` maps paper algorithm names to executable models.
- **`simulation.py`** — `generate_landscape` (deterministic synthetic predictor layers and
  the known suitability truth) and `sample_observations` (presence/absence sampling from the
  truth surface). All randomness is seeded from `plan.random_seed`.
- **`executor.py`** — `run_experiment`; `_estimator` dispatches on `plan.model.algorithm`.
- **`quality.py`** — `compute_quality`.
- **`ledger.py`** — `RunLedger` and `learn_from_runs`.
- **`cli.py`** — `compile` / `run` / `execute` / `report` subcommands.

Independent of LLM and PDF dependencies: the only runtime deps are numpy, pydantic, and
scikit-learn.
