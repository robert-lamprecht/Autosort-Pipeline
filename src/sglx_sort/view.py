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


def label_probe(config: PipelineConfig, probe: str | None = None,
                bootstrap: bool = True, with_traces: bool = True) -> Path:
    """Open the GUI in curation mode to assign good/mua/noise, then save the
    labels to imec*_sglxsort/labels.json on window close (UnitRefine step 2b).

    bootstrap=True pre-fills each unit with the current model's prediction (shown
    as a column) so you only correct mistakes — this is also the active-learning
    loop when the config points at your trained model.
    """
    _force_qt5()
    import spikeinterface.full as si
    import spikeinterface_gui

    from . import curate
    from .train import label_definitions, save_labels, labels_by_unit

    run = config.runs[0]
    probe = probe or run.probes[0]
    probe_dir = catgt.catgt_probe_dir(config.catgt_dest, run, probe)
    out_base = probe_dir / f"imec{probe}_sglxsort"
    analyzer_dir = out_base / "analyzer"
    if not analyzer_dir.exists():
        raise FileNotFoundError(f"no analyzer at {analyzer_dir} — run the pipeline first")
    analyzer = si.load_sorting_analyzer(str(analyzer_dir))

    displayed = None
    if bootstrap and config.curation.run_unitrefine and config.curation.models:
        curate.apply_unitrefine(analyzer, config.curation)
        displayed = ["classifier_label", "classifier_probability"]
        print("[label] pre-filled predictions from current model (correct, don't relabel all)")

    recording = None
    if with_traces:
        try:
            recording = sort.load_probe_recording(probe_dir, probe)
            analyzer.set_temporary_recording(recording)
        except Exception as e:
            print(f"[label] trace view disabled (recording load failed: {e})")

    app = spikeinterface_gui.mkQApp()
    win = spikeinterface_gui.MainWindow(
        analyzer,
        with_traces=recording is not None,
        curation=True,
        label_definitions=label_definitions(),
        displayed_unit_properties=displayed,
    )
    win.show()
    print("[label] assign good/mua/noise in the GUI, then CLOSE the window to save.")
    app.exec()

    curation_dict = win.controller.construct_final_curation()
    labels_path = out_base / "labels.json"
    save_labels(curation_dict, labels_path)
    n = len(labels_by_unit(curation_dict))
    print(f"[label] saved {n} unit label(s) -> {labels_path}")
    return labels_path
