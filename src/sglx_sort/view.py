"""Launch the SpikeInterface GUI (spikeinterface-gui) on a probe's analyzer,
with the UnitRefine labels shown as unit columns.

This is the SpikeInterface-native, interactive alternative to Phy: unit list,
waveforms, templates, correlograms, amplitudes, probe view, trace view, and
manual curation — all reading the SortingAnalyzer we already built.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from . import catgt, sort, curate
from .config import PipelineConfig


def _force_qt5() -> None:
    """spikeinterface-gui 0.10.0 (the newest available on Python 3.9) uses
    Qt5-style flat enums and crashes on PyQt6. This env has PyQt6, so hide it
    (and PySide6) for THIS process only — sigui then falls through to PyQt5 —
    without uninstalling anything the rest of the env may rely on."""
    os.environ.setdefault("PYQTGRAPH_QT_LIB", "PyQt5")
    for qt6 in ("PyQt6", "PySide6"):
        sys.modules.setdefault(qt6, None)


def view_probe(config: PipelineConfig, probe: str | None = None,
               with_traces: bool = True) -> None:
    _force_qt5()
    import spikeinterface.full as si
    import spikeinterface_gui

    run = config.runs[0]
    probe = probe or run.probes[0]
    probe_dir = catgt.catgt_probe_dir(config.catgt_dest, run, probe)
    analyzer_dir = probe_dir / f"imec{probe}_sglxsort" / "analyzer"
    if not analyzer_dir.exists():
        raise FileNotFoundError(f"no analyzer at {analyzer_dir} — run the pipeline first")

    analyzer = si.load_sorting_analyzer(str(analyzer_dir))
    print(f"[view] loaded analyzer: {len(analyzer.sorting.unit_ids)} units")

    displayed = None
    if config.curation.run_unitrefine and config.curation.models:
        curate.apply_unitrefine(analyzer, config.curation)
        displayed = ["classifier_label", "classifier_probability"]
        print("[view] attached UnitRefine labels (classifier_label column)")

    recording = None
    if with_traces:
        try:
            recording = sort.load_probe_recording(probe_dir, probe)
        except Exception as e:  # trace view is optional; don't block the GUI
            print(f"[view] trace view disabled (recording load failed: {e})")

    print("[view] launching spikeinterface-gui ...")
    spikeinterface_gui.run_mainwindow(
        analyzer,
        recording=recording,
        with_traces=recording is not None,
        curation=True,
        displayed_unit_properties=displayed,
        start_qt_app=True,
    )
