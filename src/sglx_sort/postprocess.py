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
    quality_metric_names: list[str],
    template_metric_names: list[str],
    n_jobs: int = -1,
):
    """Create a SortingAnalyzer and compute everything curation/export needs.

    `quality_metric_names` / `template_metric_names` are the SI metric names the
    curation model(s) require (from curate.required_metrics_for_models); they MUST
    be computed or auto_label_units raises on the missing columns.
    `ref_per_ms` sets the refractory period for the ISI-violation metric
    (region-specific, from config.region_ref_per_ms).

    compute_template_metrics auto-detects multi-channel metrics (velocity_above/
    below, spread, exp_decay) from the names, so the full list is passed directly.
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
    analyzer.compute("template_metrics", metric_names=template_metric_names)
    analyzer.compute(
        "quality_metrics",
        metric_names=quality_metric_names,
        qm_params={"isi_violation": {"isi_threshold_ms": ref_per_ms}},
        **job_kwargs,
    )
    return analyzer
