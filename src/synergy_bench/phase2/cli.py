"""Small command-line entry point for the Phase 2.2 studies."""

from __future__ import annotations

import argparse

from .adaptation_study import run_adaptation
from .fusion_study import run_fusion
from .report import build_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2.2 fusion and adaptation studies")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fusion", "adaptation"):
        run = commands.add_parser(name)
        run.add_argument("--config", required=True)
        run.add_argument("--artifacts", required=True)
        run.add_argument("--results", required=True)
    report = commands.add_parser("report")
    report.add_argument("--results", required=True)
    report.add_argument("--table", required=True)
    report.add_argument("--figure", required=True)
    args = parser.parse_args(argv)
    if args.command == "fusion":
        run_fusion(args.config, args.artifacts, args.results)
    elif args.command == "adaptation":
        run_adaptation(args.config, args.artifacts, args.results)
    else:
        build_report(args.results, args.table, args.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
