"""Command-line entry point: `sglx-sort run config.yaml` / `sglx-sort template out.yaml`."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .config import PipelineConfig
from .pipeline import run_pipeline

_TEMPLATE = Path(__file__).resolve().parents[2] / "configs" / "template.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sglx-sort", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run the pipeline from a YAML config")
    p_run.add_argument("config", help="path to YAML config")
    p_run.add_argument("--dry-run", action="store_true",
                       help="build CatGT commands and print the plan without executing")

    p_tmpl = sub.add_parser("template", help="write a starter config to edit")
    p_tmpl.add_argument("out", help="destination path for the new YAML")

    p_view = sub.add_parser("view", help="open the analyzer in the SpikeInterface GUI")
    p_view.add_argument("config", help="path to YAML config")
    p_view.add_argument("--probe", default=None, help="probe to view (default: first in run)")
    p_view.add_argument("--no-traces", action="store_true",
                        help="skip the trace view (don't load the raw recording)")

    args = parser.parse_args(argv)

    if args.cmd == "template":
        shutil.copy(_TEMPLATE, args.out)
        print(f"Wrote starter config to {args.out}")
        return 0

    if args.cmd == "run":
        config = PipelineConfig.from_yaml(args.config)
        run_pipeline(config, dry_run=args.dry_run)
        return 0

    if args.cmd == "view":
        from .view import view_probe
        config = PipelineConfig.from_yaml(args.config)
        view_probe(config, probe=args.probe, with_traces=not args.no_traces)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
