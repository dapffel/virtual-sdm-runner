from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .compiler import compile_experiment
from .executor import run_experiment
from .ledger import RunLedger, learn_from_runs
from .models import ExperimentPlan


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _write_model(path: Path, model: BaseModel) -> None:
    path.write_text(model.model_dump_json(indent=2) + "\n")


def _ledger(args: argparse.Namespace) -> RunLedger | None:
    path = getattr(args, "ledger", None)
    return RunLedger(path) if path is not None else None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="virtual-sdm-runner")
    commands = parser.add_subparsers(dest="command", required=True)

    compile_command = commands.add_parser("compile", help="Compile lit-review JSON to a plan")
    compile_command.add_argument("extracted", type=Path)
    compile_command.add_argument("plan", type=Path)
    compile_command.add_argument("--seed", type=int, default=42)

    run_command = commands.add_parser("run", help="Run a compiled experiment plan")
    run_command.add_argument("plan", type=Path)
    run_command.add_argument("result", type=Path)
    run_command.add_argument("--ledger", type=Path, help="Append this run to a JSONL ledger")

    execute_command = commands.add_parser("execute", help="Compile and run in one command")
    execute_command.add_argument("extracted", type=Path)
    execute_command.add_argument("result", type=Path)
    execute_command.add_argument("--seed", type=int, default=42)
    execute_command.add_argument("--ledger", type=Path, help="Append this run to a JSONL ledger")

    report_command = commands.add_parser(
        "report", help="Aggregate a run ledger into a capability backlog"
    )
    report_command.add_argument("ledger", type=Path, nargs="?", default=Path("runs/runs.jsonl"))
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "compile":
        plan = compile_experiment(_read_json(args.extracted), random_seed=args.seed)
        _write_model(args.plan, plan)
        return
    if args.command == "run":
        plan = ExperimentPlan.model_validate(_read_json(args.plan))
        _write_model(args.result, run_experiment(plan, ledger=_ledger(args)))
        return
    if args.command == "report":
        report = learn_from_runs(RunLedger(args.ledger).load())
        sys.stdout.write(report.model_dump_json(indent=2) + "\n")
        return

    plan = compile_experiment(_read_json(args.extracted), random_seed=args.seed)
    _write_model(args.result, run_experiment(plan, ledger=_ledger(args)))
