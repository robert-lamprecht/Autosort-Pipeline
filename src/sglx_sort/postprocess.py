"""Build a SortingAnalyzer and compute the extensions UnitRefine + Phy need."""
from __future__ import annotations

from pathlib import Path


# Extensions required before quality metrics / template metrics / UnitRefine.
_CORE_EXTENSIONS = [
    "random_spikes",
    "waveforms",
    "templates",
    "noise_levels",
    "spike_amplitudes",
    "correlograms",
    "template_similarity",
    "unit_locations",
]


def build_analyzer(recording, sorting, folder: str | Path, ref_per_ms: float):
    """Create a SortingAnalyzer and compute everything curation/export needs.

    `ref_per_ms` sets the refractory period for the ISI-violation metric
    (region-specific, from config.region_ref_per_ms).
    """
    import spikeinterface.full as si

    analyzer = si.create_sorting_analyzer(
        sorting=sorting,
        recording=recording,
        folder=str(folder),
        format="binary_folder",
        overwrite=True,
    )

    analyzer.compute(_CORE_EXTENSIONS)
    analyzer.compute("template_metrics")
    analyzer.compute(
        "quality_metrics",
        qm_params={"isi_violation": {"isi_threshold_ms": ref_per_ms}},
    )
    return analyzer
