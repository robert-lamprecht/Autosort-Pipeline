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

    p_label = sub.add_parser("label", help="label units (good/mua/noise) in the GUI, save labels.json")
    p_label.add_argument("config", help="path to YAML config")
    p_label.add_argument("--probe", default=None)
    p_label.add_argument("--no-bootstrap", action="store_true",
                         help="don't pre-fill predictions from the current model")
    p_label.add_argument("--no-traces", action="store_true")

    p_review = sub.add_parser("review",
                              help="active learning: relabel low-confidence units, then retrain")
    p_review.add_argument("config", help="path to YAML config")
    p_review.add_argument("--probe", default=None)
    p_review.add_argument("--no-traces", action="store_true")

    p_train = sub.add_parser("train", help="train a curation model from labels.json")
    p_train.add_argument("config", help="path to YAML config")
    p_train.add_argument("--probe", default=None)
    p_train.add_argument("--also", nargs="*", default=[],
                         help="extra config YAMLs whose labeled probes to pool into training")
    p_train.add_argument("--out", default=None, help="model output folder")

    p_trainphy = sub.add_parser(
        "train-phy",
        help="train a curation model from human-curated Phy/KS folders (cluster_group.tsv)")
    p_trainphy.add_argument("phy_dirs", nargs="+",
                            help="one or more Phy/KS output folders (each with cluster_group.tsv)")
    p_trainphy.add_argument("--out", required=True, help="model output folder")
    p_trainphy.add_argument("--ref-per-ms", type=float, default=2.0,
                            help="refractory period (ms) for the ISI-violation metric")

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

    if args.cmd in ("label", "review"):
        from .view import label_probe
        config = PipelineConfig.from_yaml(args.config)
        # 'review' is 'label' that always bootstraps from the current model
        label_probe(config, probe=args.probe,
                    bootstrap=(args.cmd == "review") or not getattr(args, "no_bootstrap", False),
                    with_traces=not args.no_traces)
        return 0

    if args.cmd == "train":
        from .train import train_from_config
        config = PipelineConfig.from_yaml(args.config)
        also = [PipelineConfig.from_yaml(p) for p in args.also]
        model_dir = train_from_config(config, probe=args.probe,
                                      also_configs=also, out_dir=args.out)
        print(f"Trained model: {model_dir}")
        print("Apply it by setting curation.models in your config to:")
        print(f"  - model_folder: {model_dir}")
        return 0

    if args.cmd == "train-phy":
        from .train import train_from_phy
        model_dir = train_from_phy(args.phy_dirs, args.out, ref_per_ms=args.ref_per_ms)
        print(f"Trained model: {model_dir}")
        print("Apply it by setting curation.models in your config to:")
        print(f"  - model_folder: {model_dir}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
