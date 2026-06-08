"""Build a SortingAnalyzer and compute the extensions UnitRefine + Phy need.

The UnitRefine models require a fairly complete metric set, including PC-based
quality metrics (isolation_distance, l_ratio, d_prime, silhouette, nn_*), drift
metrics (need spike_locations), and multi-channel template metrics (velocity,
spread, exp_decay). Computing `principal_components` is the expensive step.
"""
from __future__ import annotations

from pathlib import Path

# Extensions in dependency order. principal_components + spike_locations are the
# costly ones but are required by the UnitRefine quality-metric feature set.
_EXTENSIONS = [
    "random_spikes",
    "waveforms",
    "templates",
    "noise_levels",
    "spike_amplitudes",
    "spike_locations",        # -> drift metrics
    "correlograms",
    "template_similarity",
    "unit_locations",
    "principal_components",   # -> isolation_distance, l_ratio, d_prime, silhouette, nn_*
]


def build_analyzer(
    recording,
    sorting,
    folder: str | Path,
    ref_per_ms: float,
    *,
    n_jobs: int = -1,
):
    """Create a SortingAnalyzer and compute everything curation/export needs.

    `ref_per_ms` sets the refractory period for the ISI-violation metric
    (region-specific, from config.region_ref_per_ms).
    """
    import spikeinterface.full as si

    job_kwargs = dict(n_jobs=n_jobs, progress_bar=True)

    analyzer = si.create_sorting_analyzer(
        sorting=sorting,
        recording=recording,
        folder=str(folder),
        format="binary_folder",
        overwrite=True,
    )

    analyzer.compute(_EXTENSIONS, **job_kwargs)
    analyzer.compute(
        "template_metrics",
        include_multi_channel_metrics=True,
    )
    analyzer.compute(
        "quality_metrics",
        qm_params={"isi_violation": {"isi_threshold_ms": ref_per_ms}},
        **job_kwargs,
    )
    return analyzer
