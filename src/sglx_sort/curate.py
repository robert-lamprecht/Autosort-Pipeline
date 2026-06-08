"""UnitRefine automated curation.

UnitRefine = pretrained SpikeInterface classifier models (hosted on HuggingFace)
that label units from their quality + template metrics. Stage 1 separates
noise from neural units; optional stage 2 splits neural units into SUA vs MUA.

Labels are written back onto the analyzer's sorting as a property so they flow
through to the Phy export for your manual review.
"""
from __future__ import annotations

from .config import CurationConfig


def apply_unitrefine(analyzer, cur: CurationConfig):
    """Run UnitRefine on a SortingAnalyzer; return a dict of {unit_id: label}.

    Requires the metric extensions to already be computed (see postprocess).
    """
    # Signature confirmed against spikeinterface 0.103.2:
    # auto_label_units(sorting_analyzer, repo_id=, model_name=, trust_model=, ...)
    from spikeinterface.curation import auto_label_units

    # Stage 1: noise vs neural
    labels = auto_label_units(
        sorting_analyzer=analyzer,
        repo_id=cur.noise_model_repo,
        model_name=cur.noise_model_name,
        trust_model=cur.trust_model,
    )

    # Stage 2 (optional): SUA vs MUA on the neural units
    if cur.apply_sua_mua:
        sua_mua = auto_label_units(
            sorting_analyzer=analyzer,
            repo_id=cur.sua_mua_model_repo,
            model_name=cur.sua_mua_model_name,
            trust_model=cur.trust_model,
        )
        labels = _merge_labels(labels, sua_mua)

    _attach_labels(analyzer, labels)
    return labels


def _merge_labels(noise_neural, sua_mua):
    """Keep 'noise' from stage 1; for neural units, take the SUA/MUA label."""
    merged = {}
    for unit_id, lab in _as_items(noise_neural):
        if str(lab).lower() == "noise":
            merged[unit_id] = "noise"
        else:
            merged[unit_id] = dict(_as_items(sua_mua)).get(unit_id, lab)
    return merged


def _attach_labels(analyzer, labels):
    """Write labels as a sorting property named 'unitrefine_label'."""
    sorting = analyzer.sorting
    ordered = [dict(_as_items(labels)).get(uid) for uid in sorting.unit_ids]
    sorting.set_property("unitrefine_label", ordered)


def _as_items(labels):
    """Normalize auto_label_units output (DataFrame / dict / list) to (id, label) pairs."""
    if hasattr(labels, "iterrows"):  # pandas DataFrame
        col = "prediction" if "prediction" in labels.columns else labels.columns[-1]
        return list(zip(labels.index, labels[col]))
    if isinstance(labels, dict):
        return list(labels.items())
    return list(enumerate(labels))
