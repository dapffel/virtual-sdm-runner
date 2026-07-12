from pathlib import Path

from virtual_sdm_runner import RunLedger, compile_experiment, learn_from_runs, run_experiment


def _extraction(title: str, algorithm: str) -> dict:
    return {
        "study": {"title": title},
        "occurrence": {"total_presences": 120, "total_absences": 140},
        "predictors": {"variables": ["BIO1", "BIO12", "elevation"]},
        "models": [{"algorithm": algorithm}],
        "evaluation": {"cv_strategy": "5-fold CV"},
    }


def test_ledger_round_trips(tmp_path: Path) -> None:
    ledger = RunLedger(tmp_path / "runs.jsonl")
    plan = compile_experiment(_extraction("Toad paper", "MaxEnt"))

    run_experiment(plan, ledger=ledger)
    run_experiment(plan, ledger=ledger)

    records = ledger.load()
    assert len(records) == 2
    assert records[0].source_title == "Toad paper"
    assert records[0].unsupported_steps[0].paper_value == "MaxEnt"


def test_learn_ranks_capability_gaps(tmp_path: Path) -> None:
    ledger = RunLedger(tmp_path / "runs.jsonl")
    # MaxEnt appears on two distinct papers, BRT on one.
    run_experiment(compile_experiment(_extraction("Paper A", "MaxEnt")), ledger=ledger)
    run_experiment(compile_experiment(_extraction("Paper B", "MaxEnt")), ledger=ledger)
    run_experiment(compile_experiment(_extraction("Paper C", "BRT")), ledger=ledger)

    report = learn_from_runs(ledger.load())

    assert report.num_runs == 3
    assert report.num_papers == 3
    assert report.capability_gaps[0].code == "unsupported_model_algorithm"
    assert report.capability_gaps[0].count == 3
    assert set(report.capability_gaps[0].example_paper_values) == {"MaxEnt", "BRT"}
    assert sum(report.grade_breakdown.values()) == 3


def test_learn_from_empty_ledger(tmp_path: Path) -> None:
    report = learn_from_runs(RunLedger(tmp_path / "missing.jsonl").load())

    assert report.num_runs == 0
    assert report.capability_gaps == []
