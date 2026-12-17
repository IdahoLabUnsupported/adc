"""Command-line interface for config-driven ADC execution."""
from __future__ import annotations

import argparse
from .pipeline import load_config, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="adc", description="Accumulation-Decay Curves modeling pipelines")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run an ADC pipeline from YAML configuration")
    run.add_argument("--config", required=True, help="Path to YAML config")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        run_pipeline(load_config(args.config))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
