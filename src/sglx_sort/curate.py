"""UnitRefine automated curation + metric-requirement derivation.

UnitRefine = pretrained SpikeInterface classifier models (HuggingFace-hosted) that
label units from their quality + template metrics. `auto_label_units` does NOT
compute metrics — it reads whatever is already on the analyzer and raises if a
required column is missing. So the analyzer must be built with exactly the metrics
the model expects. `required_metrics_for_models` derives that set from each
model's model_info.json, mapping required output columns -> SI metric names.

`auto_label_units` returns a DataFrame (columns ['prediction','probability'],
indexed by unit_id) and sets the sorting's 'classifier_label' /
'classifier_probability' properties — which flow through to the Phy export.
"""
from __future__ import annotations

import json

from .config import CurationConfig


# Standard UnitRefine metric set (SI quality-metric names, not output columns).
# Used as a fallback if a model's model_info.json can't be fetched (e.g. offline).
_DEFAULT_QUALITY_METRICS = [
    "num_spikes", "firing_rate", "presence_ratio", "snr", "isi_violation",
    "rp_violation", "sliding_rp_violation", "amplitude_cutoff", "amplitude_median",
    "amplitude_cv", "synchrony", "firing_range", "drift", "isolation_distance",
    "l_ratio", "d_prime", "silhouette", "nearest_neighbor",
]
_DEFAULT_TEMPLATE_METRICS = [
    "peak_to_valley", "peak_trough_ratio", "half_width", "repolarization_slope",
    "recovery_slope", "num_positive_peaks", "num_negative_peaks",
    "velocity_above", "velocity_below", "exp_decay", "spread",
]


def required_metrics_for_models(models) -> tuple[list[str], list[str]]:
    """Return (quality_metric_names, template_metric_names) needed by all models.

    Each model's model_info.json declares the *output columns* it was trained on.
    Quality columns are mapped back to SI quality-metric names via SpikeInterface's
    `qm_compute_name_to_column_names` (e.g. 'nn_hit_rate' -> 'nearest_neighbor',
    'sync_spike_2' -> 'synchrony'). Template names are already SI names.

    Falls back to the standard UnitRefine set if `models` is empty or any
    model_info can't be fetched, so the pipeline still runs offline.
    """
    if not models:
        return list(_DEFAULT_QUALITY_METRICS), list(_DEFAULT_TEMPLATE_METRICS)

    from spikeinterface.qualitymetrics import qm_compute_name_to_column_names

    compute_names = set(qm_compute_name_to_column_names)         # SI metric names
    col_to_metric = {
        col: si_name
        for si_name, cols in qm_compute_name_to_column_names.items()
        for col in cols
    }

    quality_cols: set[str] = set()
    template_names: set[str] = set()
    for m in models:
        try:
            q_cols, t_names = _fetch_required_columns(m.repo_id, m.model_folder, m.model_name)
        except Exception as e:  # offline / repo layout change -> safe default
            print(f"[curate] could not read metric requirements for {m.repo_id} "
                  f"({type(e).__name__}: {e}); using standard UnitRefine metric set")
            return list(_DEFAULT_QUALITY_METRICS), list(_DEFAULT_TEMPLATE_METRICS)
        quality_cols |= q_cols
        template_names |= t_names

    # model_info.json may list either output *columns* (HuggingFace UnitRefine
    # models, e.g. 'nn_hit_rate') or SI *metric* names (our locally trained models,
    # e.g. 'nearest_neighbor'). Accept both: pass metric names through, map columns
    # back to their metric. Anything that's neither is genuinely unknown.
    quality_metrics: set[str] = set()
    unmapped: list[str] = []
    for c in quality_cols:
        if c in compute_names:
            quality_metrics.add(c)
        elif c in col_to_metric:
            quality_metrics.add(col_to_metric[c])
        else:
            unmapped.append(c)
    if unmapped:
        print(f"[curate] warning: required quality columns with no SI metric mapping "
              f"(will be skipped): {sorted(unmapped)}")

    return sorted(quality_metrics), sorted(template_names)


def _fetch_required_columns(repo_id, model_folder=None, model_name=None) -> tuple[set[str], set[str]]:
    from pathlib import Path

    if model_folder:
        path = Path(model_folder) / "model_info.json"
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=repo_id, filename="model_info.json")
    with open(path) as f:
        info = json.load(f)
    mp = info.get("metric_params", {})
    q = set(mp.get("quality_metric_params", {}).get("metric_names", []))
    t = set(mp.get("template_metric_params", {}).get("metric_names", []))
    if not q and not t:
        raise ValueError("model_info.json contains no metric_names")
    return q, t


def apply_unitrefine(analyzer, cur: CurationConfig) -> dict:
    """Apply each configured model. Returns {repo_id: predictions DataFrame}.

    Requires the metric extensions to already be computed (see postprocess) with
    the names from `required_metrics_for_models` — auto_label_units will raise if
    a required metric column is missing.
    """
    from spikeinterface.curation import auto_label_units

    results: dict = {}
    for m in cur.models:
        df = auto_label_units(
            sorting_analyzer=analyzer,
            model_folder=m.model_folder,
            repo_id=None if m.model_folder else m.repo_id,
            model_name=m.model_name,
            # locally trained models are ours -> trust on load; remote -> allow-list
            trust_model=bool(m.model_folder),
            trusted=None if m.model_folder else m.trusted,
            label_conversion=m.label_conversion,
        )
        # auto_label_units already set 'classifier_label'; copy to a stable,
        # per-model property so multiple models don't clobber each other.
        analyzer.sorting.set_property(f"label_{_tag(m.ident())}", df["prediction"].to_list())
        results[m.ident()] = df
    return results


def label_counts(results: dict) -> dict:
    """{repo_id: {label: count}} from the per-model prediction DataFrames."""
    return {
        repo: df["prediction"].value_counts().to_dict()
        for repo, df in results.items()
    }


def _tag(ident: str) -> str:
    from pathlib import Path
    return Path(ident).name.replace("-", "_")
