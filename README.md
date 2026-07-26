# virtual-sdm-runner

Compile structured methodology extracted by `lit-review` into a validated,
reproducible virtual-species experiment.

The runner supports one complete, executable path:

```text
lit-review JSON
    -> ExperimentPlan
    -> synthetic environmental grid and known virtual-species truth
    -> presence/absence sampling
    -> SDM (logistic regression, random forest, or MaxEnt) with random or spatial-block CV
    -> metrics against observations and known truth
```

Executable model algorithms: **logistic regression** (`GLM`, `logistic`), **random forest**
(`RF`, `random forest`), and **MaxEnt** (`MaxEnt`, `maxnet`, `maximum entropy`) — implemented
as a maxnet-style penalized logistic regression over expanded feature classes (linear,
quadratic, products), the standard dependency-free equivalent of Phillips' Maxent. A paper
method outside this set is recorded as an unsupported step rather than silently substituted.

Unsupported paper methods are never silently executed. The compiler records them in
`unsupported_steps` and records every fallback in `assumptions`. Both are typed records
with a stable `code`, so they aggregate across runs (see the learning loop below)
rather than being opaque strings. Detection spans several method dimensions — the model
algorithm, the cross-validation design (other non-random designs such as buffered,
environmental-block, or leave-one-out CV are downgraded to random k-fold and flagged), the
occurrence design (anything other than presence-absence), and projection/transfer to another
time or region — so the backlog reflects real papers rather than model choice alone.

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

# Self-assessment against the known virtual truth.
print(result.quality.grade)          # 'pass', 'marginal', or 'fail'
print(result.quality.score)          # 0.0 - 1.0
print(result.quality.sign_recovery)  # fraction of coefficient signs recovered
print(result.quality.reasons)        # ['AUC 0.65 below 0.7', ...]

for assumption in result.assumptions:
    print(assumption.code, assumption.message)
for step in result.unsupported_steps:
    print(step.feature, step.paper_value)
```

## Cross-validation

Two evaluation designs are executable. **Random** stratified k-fold is the default. **Spatial
block** CV tiles the grid into `n_blocks_per_axis` blocks per side and holds out whole blocks
(via `GroupKFold`), so spatially autocorrelated neighbours cannot leak between train and test.
The compiler selects it automatically when the paper describes spatial/block/checkerboard CV;
other non-random designs are downgraded to random k-fold and recorded as an unsupported step.

## Quality gate

Because the experiment is *virtual*, the true response used to generate the species is
known. `run_experiment` exploits that to grade itself: `compute_quality` checks whether
the fitted model recovered the sign of every true coefficient and whether its predictions
track the true suitability surface (`truth_correlation`, `auc`, `tss`), returning a
`pass`/`marginal`/`fail` `QualityScore` with human-readable `reasons`.

Models without predictor-aligned coefficients — random forest (none) and MaxEnt (fit over an
expanded feature basis) — report `sign_recovery` as `None`, so grading rests on the metric
floors alone; such a model is neither rewarded nor penalized for a signal it cannot produce.

## Learning loop

Runs are stateless by default, but an optional `RunLedger` closes the loop: pass one to
`run_experiment` (or `--ledger` on the CLI) and each result is appended to an append-only
JSONL log. `learn_from_runs` then aggregates that log into a `LearningReport`:

- **`capability_gaps`** — paper methods that could not be executed, ranked by how many
  papers hit them. This *is* the backlog: it tells you which contract extension
  (rasters, sampling bias, autocorrelated predictors, …) would unlock the most real papers next.
- **`frequent_assumptions`** — where the compiler guesses most, i.e. where extraction or
  the contract is weakest.

```python
from virtual_sdm_runner import RunLedger, learn_from_runs, run_experiment

ledger = RunLedger("runs/runs.jsonl")
run_experiment(plan, ledger=ledger)          # append this run

report = learn_from_runs(ledger.load())      # aggregate the whole log
for gap in report.capability_gaps:
    print(gap.count, gap.feature, gap.example_paper_values)
```

The loop is entirely opt-in: with no ledger nothing is written and `run_experiment` stays
a pure function.

## CLI

```bash
virtual-sdm-runner compile extraction.json plan.json --seed 42
virtual-sdm-runner run plan.json result.json

# Or compile and run directly:
virtual-sdm-runner execute extraction.json result.json --seed 42

# Record runs to a ledger, then aggregate it into a capability backlog:
virtual-sdm-runner execute extraction.json result.json --ledger runs/runs.jsonl
virtual-sdm-runner report runs/runs.jsonl
```

## Boundary with `lit-review`

The compiler accepts either the `SDMRequirements` object itself or the full
`PipelineResult` wrapper. It reads only the stable public fields it needs and ignores
additional fields, keeping this package independent of LLM and PDF dependencies.

`ExperimentPlan.schema_version` is the versioned execution contract. Future additions
such as raster inputs, sampling bias, autocorrelated predictor noise, and projections
should extend that contract only alongside an executable implementation and tests.
