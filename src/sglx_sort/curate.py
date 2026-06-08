"""UnitRefine automated curation.

UnitRefine = pretrained SpikeInterface classifier models (HuggingFace-hosted) that
label units from their quality + template metrics. `auto_label_units` returns a
DataFrame (columns ['prediction','probability'], indexed by unit_id) and sets the
sorting's 'classifier_label' / 'classifier_probability' properties — which flow
through to the Phy export for manual review.

Models are applied in order. The last model determines 'classifier_label'; each
model's predictions are also preserved as a 'label_<tag>' sorting property.
"""
from __future__ import annotations

from .config import CurationConfig


def apply_unitrefine(analyzer, cur: CurationConfig) -> dict:
    """Apply each configured model. Returns {repo_id: predictions DataFrame}.

    Requires the metric extensions to already be computed (see postprocess).
    """
    from spikeinterface.curation import auto_label_units

    results: dict = {}
    for m in cur.models:
        df = auto_label_units(
            sorting_analyzer=analyzer,
            repo_id=m.repo_id,
            model_name=m.model_name,
            trusted=m.trusted,
            label_conversion=m.label_conversion,
        )
        # auto_label_units already set 'classifier_label'; copy to a stable,
        # per-model property so multiple models don't clobber each other.
        analyzer.sorting.set_property(f"label_{_tag(m.repo_id)}", df["prediction"].to_list())
        results[m.repo_id] = df
    return results


def label_counts(results: dict) -> dict:
    """{repo_id: {label: count}} from the per-model prediction DataFrames."""
    return {
        repo: df["prediction"].value_counts().to_dict()
        for repo, df in results.items()
    }


def _tag(repo_id: str) -> str:
    return repo_id.split("/")[-1].replace("-", "_")
