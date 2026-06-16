"""Orchestrate the full pipeline for a config: CatGT -> KS4 -> metrics -> UnitRefine -> Phy.

CatGT runs once per run (all probes in one call). Sorting + curation run per probe.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from . import catgt, sort, postprocess, curate, export
from .config import PipelineConfig, RunSpec


def run_pipeline(config: PipelineConfig, *, dry_run: bool = False) -> None:
    config.validate()

    for run in config.runs:
        catgt_argv = None
        if config.catgt.run:
            catgt_argv = catgt.run_catgt(
                config.catgt, run, config.npx_directory, config.catgt_dest,
                dry_run=dry_run,
            )
        else:
            print(f"[pipeline] CatGT disabled; using existing output for run {run.name}")

        if dry_run:
            for probe in run.probes:
                print(f"[dry-run] would sort {run.name} imec{probe} -> "
                      f"{catgt.catgt_probe_dir(config.catgt_dest, run, probe)}")
            continue

        # Metrics the curation model(s) require — computed once, used for every probe.
        quality_metrics, template_metrics = curate.required_metrics_for_models(
            config.curation.models
        )

        for i, probe in enumerate(run.probes):
            _process_probe(config, run, probe, i, catgt_argv,
                           quality_metrics, template_metrics)


def _process_probe(config, run: RunSpec, probe: str, idx: int, catgt_argv,
                   quality_metrics: list[str], template_metrics: list[str]):
    probe_dir = catgt.catgt_probe_dir(config.catgt_dest, run, probe)
    region = config.region_for(run, idx)
    ref_per_ms = config.region_ref_per_ms.get(region, config.region_ref_per_ms["default"])
    print(f"\n=== {run.name} imec{probe} (region={region}, ref={ref_per_ms} ms) ===")

    # Distinct from the old ecephys pipeline's "imec{probe}_ks4" so we never
    # overwrite existing sorted data sitting in the same probe folder.
    out_base = probe_dir / f"imec{probe}_sglxsort"
    ks_dir = out_base / "sorting"
    analyzer_dir = out_base / "analyzer"
    phy_dir = out_base / "phy"

    # Resume: reuse a complete analyzer if present (skips the ~2 h rebuild).
    analyzer = postprocess.load_analyzer_if_complete(analyzer_dir)
    if analyzer is not None:
        print(f"[pipeline] reusing existing analyzer, skipping metric compute: {analyzer_dir}")
    else:
        recording = sort.load_probe_recording(probe_dir, probe)
        sorting = sort.run_kilosort4(recording, ks_dir, config.ks4)
        analyzer = postprocess.build_analyzer(
            recording, sorting, analyzer_dir, ref_per_ms,
            quality_metric_names=quality_metrics,
            template_metric_names=template_metrics,
        )

    results = {}
    label_counts = {}
    if config.curation.run_unitrefine:
        results = curate.apply_unitrefine(analyzer, config.curation)
        label_counts = curate.label_counts(results)
        print(f"[pipeline] UnitRefine labels: {label_counts}")

    if (phy_dir / "params.py").exists():
        print(f"[pipeline] phy export already present, skipping: {phy_dir}")
    else:
        export.export_to_phy(analyzer, phy_dir)

    # Write UnitRefine labels as Phy columns (export_to_phy doesn't); also
    # backfills an already-exported phy folder.
    if results:
        export.write_phy_labels(phy_dir, results)
        print(f"[pipeline] wrote UnitRefine labels -> {phy_dir / 'cluster_classifier_label.tsv'}")

    # A manifest failure must never discard a multi-hour run.
    try:
        export.write_manifest(
            out_base,
            run_name=run.name,
            probe=probe,
            catgt_argv=catgt_argv,
            ks4_params=asdict(config.ks4),
            unitrefine_repos=[m.repo_id for m in config.curation.models],
            label_counts=label_counts,
        )
    except Exception as e:
        print(f"[pipeline] warning: manifest write failed ({type(e).__name__}: {e})")
    print(f"[pipeline] done: {phy_dir}")
