"""Regression tests for the UnitRefine metric-requirement derivation.

These guard the column<->metric mapping: if SpikeInterface renames a metric or
drops a column, the standard UnitRefine set would silently stop covering the
model's required columns and curation would crash at runtime. Skipped if
spikeinterface isn't importable.
"""
import pytest

pytest.importorskip("spikeinterface")

from sglx_sort import curate

# The 26 quality output columns the UnitRefine SUA classifier requires
# (from model_info.json). Hardcoded so the test is offline and stable.
REQUIRED_QUALITY_COLUMNS = {
    "num_spikes", "firing_rate", "presence_ratio", "snr",
    "isi_violations_ratio", "isi_violations_count", "rp_contamination",
    "rp_violations", "sliding_rp_violation", "amplitude_cutoff",
    "amplitude_median", "amplitude_cv_median", "amplitude_cv_range",
    "sync_spike_2", "sync_spike_4", "sync_spike_8", "firing_range",
    "drift_ptp", "drift_std", "drift_mad", "isolation_distance", "l_ratio",
    "d_prime", "silhouette", "nn_hit_rate", "nn_miss_rate",
}
REQUIRED_TEMPLATE_METRICS = {
    "peak_to_valley", "peak_trough_ratio", "half_width", "repolarization_slope",
    "recovery_slope", "num_positive_peaks", "num_negative_peaks",
    "velocity_above", "velocity_below", "exp_decay", "spread",
}


def _columns_for(metric_names):
    from spikeinterface.qualitymetrics import qm_compute_name_to_column_names
    cols = set()
    for m in metric_names:
        cols |= set(qm_compute_name_to_column_names[m])  # KeyError = invalid SI name
    return cols


def test_default_quality_metrics_are_valid_si_names():
    # Every default name must be a real SI metric (KeyError otherwise)
    _columns_for(curate._DEFAULT_QUALITY_METRICS)


def test_default_quality_set_covers_required_columns():
    produced = _columns_for(curate._DEFAULT_QUALITY_METRICS)
    missing = REQUIRED_QUALITY_COLUMNS - produced
    assert not missing, f"default metric set misses required columns: {sorted(missing)}"


def test_default_set_avoids_expensive_unneeded_metrics():
    # nn_isolation / nn_noise_overlap are costly and NOT required by the model
    assert "nn_isolation" not in curate._DEFAULT_QUALITY_METRICS
    assert "nn_noise_overlap" not in curate._DEFAULT_QUALITY_METRICS


def test_template_defaults_match_required():
    assert set(curate._DEFAULT_TEMPLATE_METRICS) == REQUIRED_TEMPLATE_METRICS


def test_empty_models_returns_defaults():
    q, t = curate.required_metrics_for_models([])
    assert q == curate._DEFAULT_QUALITY_METRICS
    assert t == curate._DEFAULT_TEMPLATE_METRICS
