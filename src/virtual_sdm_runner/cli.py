from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .compiler import compile_experiment
from .executor import run_experiment
from .models import ExperimentPlan


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _write_model(path: Path, model: BaseModel) -> None:
    path.write_text(model.model_dump_json(indent=2) + "\n")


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

    execute_command = commands.add_parser("execute", help="Compile and run in one command")
    execute_command.add_argument("extracted", type=Path)
    execute_command.add_argument("result", type=Path)
    execute_command.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "compile":
        plan = compile_experiment(_read_json(args.extracted), random_seed=args.seed)
        _write_model(args.plan, plan)
        return
    if args.command == "run":
        plan = ExperimentPlan.model_validate(_read_json(args.plan))
        _write_model(args.result, run_experiment(plan))
        return

    plan = compile_experiment(_read_json(args.extracted), random_seed=args.seed)
    _write_model(args.result, run_experiment(plan))
