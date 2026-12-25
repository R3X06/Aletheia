"""Command line: prepare, generate, grade, score, report. `experiment` comes with milestone M5."""

import argparse
from pathlib import Path

from labelbudget.config import load_experiment_config
from labelbudget.data.prepare import prepare
from labelbudget.evaluate.pilot import report_run
from labelbudget.generate.runner import generate
from labelbudget.grade.run import grade_run
from labelbudget.score.run import score_run


def _positive(text: str) -> int:
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="labelbudget", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "generate", "grade", "score", "report"):
        command = commands.add_parser(name)
        command.add_argument("config", type=Path)
        if name in ("prepare", "generate"):
            command.add_argument("--limit", type=_positive, help="questions per domain")
        if name != "prepare":
            command.add_argument(
                "--run", type=Path, required=name != "generate", help="run directory"
            )
        if name == "generate":
            command.add_argument("--backend", choices=["cpu", "vulkan", "cuda"], required=True)
        if name == "report":
            command.add_argument("--hand-check", type=Path, help="completed hand_check.csv")
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = load_experiment_config(args.config)
    match args.command:
        case "prepare":
            prepare(config, args.limit)
        case "generate":
            generate(config, args.backend, args.run, args.limit)
        case "grade":
            grade_run(config, args.run)
        case "score":
            score_run(args.run)
        case "report":
            report_run(args.run, args.hand_check)


if __name__ == "__main__":
    main()
