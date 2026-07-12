"""Persist experiment runs and learn from their accumulated history.

Every ``run_experiment`` call is stateless: it returns a rich ``ExperimentResult``
but nothing survives the process. ``RunLedger`` closes that loop by appending one
``RunRecord`` per run to a JSONL file, and ``learn_from_runs`` aggregates those
records into a ``LearningReport``.

The report is the input to the project's roadmap: ``capability_gaps`` ranks the
paper methods that most often could *not* be executed (the backlog for extending
the executable contract), while ``frequent_assumptions`` shows where the compiler
is guessing most (where extraction or the contract is weakest). Both are opt-in;
with no ledger path nothing is written and the pipeline is unchanged.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .models import (
    AssumptionFrequency,
    CapabilityGap,
    ExperimentResult,
    LearningReport,
    RunRecord,
)


def _signature(result: ExperimentResult) -> str:
    """Group runs by paper. Same paper re-run keeps one ``num_papers`` slot."""
    return result.source_title.strip().lower()


class RunLedger:
    """Append-only JSONL log of experiment runs, one ``RunRecord`` per line."""

    def __init__(self, path: str | Path = Path("runs/runs.jsonl")) -> None:
        self.path = Path(path)

    def record(self, result: ExperimentResult, *, signature: str | None = None) -> RunRecord:
        """Turn a result into a ``RunRecord`` and append it to the log."""
        record = RunRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            schema_version=result.schema_version,
            source_title=result.source_title,
            signature=signature or _signature(result),
            model_algorithm=result.model_algorithm,
            quality_grade=result.quality.grade,
            quality_score=result.quality.score,
            metrics=result.metrics,
            assumptions=list(result.assumptions),
            unsupported_steps=list(result.unsupported_steps),
        )
        self.append(record)
        return record

    def append(self, record: RunRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(record.model_dump_json() + "\n")

    def load(self) -> list[RunRecord]:
        if not self.path.exists():
            return []
        records: list[RunRecord] = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if line:
                records.append(RunRecord.model_validate_json(line))
        return records


def learn_from_runs(records: list[RunRecord]) -> LearningReport:
    """Aggregate stored runs into a ranked backlog for what to build next."""
    grade_breakdown: Counter[str] = Counter()
    gap_counts: Counter[str] = Counter()
    gap_feature: dict[str, str] = {}
    gap_examples: dict[str, list[str]] = defaultdict(list)
    assumption_counts: Counter[str] = Counter()
    assumption_example: dict[str, str] = {}
    signatures: set[str] = set()

    for record in records:
        signatures.add(record.signature)
        grade_breakdown[record.quality_grade] += 1
        for step in record.unsupported_steps:
            gap_counts[step.code] += 1
            gap_feature[step.code] = step.feature
            if step.paper_value and step.paper_value not in gap_examples[step.code]:
                gap_examples[step.code].append(step.paper_value)
        for assumption in record.assumptions:
            assumption_counts[assumption.code] += 1
            assumption_example.setdefault(assumption.code, assumption.message)

    capability_gaps = [
        CapabilityGap(
            code=code,
            feature=gap_feature[code],
            count=count,
            example_paper_values=gap_examples[code][:5],
        )
        for code, count in gap_counts.most_common()
    ]
    frequent_assumptions = [
        AssumptionFrequency(code=code, count=count, example_message=assumption_example[code])
        for code, count in assumption_counts.most_common()
    ]

    return LearningReport(
        num_runs=len(records),
        num_papers=len(signatures),
        grade_breakdown=dict(grade_breakdown),
        capability_gaps=capability_gaps,
        frequent_assumptions=frequent_assumptions,
    )
