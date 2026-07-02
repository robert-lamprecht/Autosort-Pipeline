"""Train a curation classifier from manually-labeled units (UnitRefine step 3).

Labels are captured by `sglx-sort label` (the GUI curation dict, saved as
labels.json). Here we turn them into per-unit targets, subset each analyzer to
its labeled units, and call spikeinterface.curation.train_model. The output model
folder can then be applied via a CurationModel(model_folder=...).

Designed to pool multiple sessions: pass several (analyzer, labels) pairs and the
model trains on the union — the path from a per-session model to a reusable one.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

LABEL_CATEGORY = "quality"            # the exclusive category we train on
LABEL_OPTIONS = ["good", "mua", "noise"]


def label_definitions() -> dict:
    """SI curation label_definitions for the GUI (good/mua/noise, exclusive)."""
    return {LABEL_CATEGORY: {"label_options": list(LABEL_OPTIONS), "exclusive": True}}


def save_labels(curation_dict: dict, path: str | Path) -> None:
    with open(path, "w") as f:
        json.dump(curation_dict, f, indent=2)


def load_labels(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def labels_by_unit(curation_dict: dict) -> dict:
    """{unit_id: label} for units that were assigned a LABEL_CATEGORY label."""
    from spikeinterface.curation import curation_label_to_dataframe

    df = curation_label_to_dataframe(curation_dict)
    if LABEL_CATEGORY not in df.columns:
        return {}
    col = df[LABEL_CATEGORY].dropna()
    return {uid: str(v) for uid, v in col.items() if str(v) != ""}


def train(
    analyzers_and_labels: list[tuple],
    metric_names: list[str],
    output_dir: str | Path,
    *,
    overwrite: bool = True,
):
    """Train a model from [(analyzer, {unit_id: label}), ...].

    Each analyzer is subset to its labeled units; train_model pools them all.
    Returns the output_dir (a model folder usable as CurationModel.model_folder).
    """
    from spikeinterface.curation import train_model

    sub_analyzers = []
    label_lists = []
    total = 0
    for analyzer, unit_labels in analyzers_and_labels:
        labeled = [uid for uid in analyzer.sorting.unit_ids if uid in unit_labels]
        if not labeled:
            continue
        sub = analyzer.select_units(labeled)
        sub_analyzers.append(sub)
        label_lists.append([unit_labels[uid] for uid in labeled])
        total += len(labeled)

    if not sub_analyzers:
        raise ValueError("no labeled units found to train on")

    n_classes = len(set(l for lst in label_lists for l in lst))
    print(f"[train] {total} labeled units across {len(sub_analyzers)} session(s), "
          f"{n_classes} classes")

    output_dir = Path(output_dir)
    train_model(
        mode="analyzers",
        analyzers=sub_analyzers,
        labels=label_lists,
        metric_names=metric_names,
        folder=str(output_dir),
        overwrite=overwrite,
    )
    print(f"[train] model written to {output_dir}")
    return output_dir


def _probe_paths(config, probe=None):
    from . import catgt
    run = config.runs[0]
    probe = probe or run.probes[0]
    base = catgt.catgt_probe_dir(config.catgt_dest, run, probe) / f"imec{probe}_sglxsort"
    return base / "analyzer", base / "labels.json"


def train_from_config(config, probe=None, also_configs=None, out_dir=None):
    """Train from this config's labeled probe, optionally pooling other sessions
    (`also_configs`: list of loaded PipelineConfig). Returns the model folder."""
    import spikeinterface.full as si

    pairs = []
    for cfg, prb in [(config, probe)] + [(c, None) for c in (also_configs or [])]:
        analyzer_dir, labels_path = _probe_paths(cfg, prb)
        if not labels_path.exists():
            raise FileNotFoundError(f"no labels at {labels_path} — run 'sglx-sort label' first")
        analyzer = si.load_sorting_analyzer(str(analyzer_dir))
        pairs.append((analyzer, labels_by_unit(load_labels(labels_path))))

    # metric features = the quality + template columns already computed
    a0 = pairs[0][0]
    metric_names = (list(a0.get_extension("quality_metrics").get_data().columns)
                    + list(a0.get_extension("template_metrics").get_data().columns))

    out_dir = Path(out_dir) if out_dir else Path(config.catgt_dest) / "sglxsort_model"
    return train(pairs, metric_names, out_dir)


# ---------------------------------------------------------------------------
# Training from pre-existing Phy-curated KS folders (the human-sorted datasets).
#
# Unlike train_from_config, these sessions were curated in Phy, not the SI GUI:
# the human labels live in cluster_group.tsv (good/mua/noise) rather than a
# labels.json. We read those labels, rebuild the analyzer + metrics the model
# trains on, and pool the sessions through the same train().
# ---------------------------------------------------------------------------

def labels_from_phy(phy_dir: str | Path) -> dict:
    """{cluster_id(int): label} from Phy's cluster_group.tsv.

    Keeps only the classes we train on (good/mua/noise); 'unsorted', blank, and
    any other Phy group are dropped so they never enter training.
    """
    path = Path(phy_dir) / "cluster_group.tsv"
    if not path.exists():
        raise FileNotFoundError(f"no cluster_group.tsv in {phy_dir} (is this a curated Phy folder?)")
    out: dict[int, str] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            grp = (row.get("group") or "").strip().lower()
            if grp in LABEL_OPTIONS:
                out[int(row["cluster_id"])] = grp
    return out


def _recording_for_phy(phy_dir: Path):
    """Locate and load the recording a Phy folder was sorted from.

    Phy's params.py records dat_path (the CatGT .ap.bin, usually one dir up). We
    read the probe index off that filename and reuse the pipeline's robust
    SpikeGLX loader on the containing folder (.meta lives beside the .bin).
    """
    from . import sort

    params = phy_dir / "params.py"
    if not params.exists():
        raise FileNotFoundError(f"no params.py in {phy_dir}")
    ns: dict = {}
    exec(params.read_text(), ns)  # trusted local file: defines dat_path, sample_rate, ...
    dat = (phy_dir / ns["dat_path"]).resolve()
    if not dat.exists():
        raise FileNotFoundError(
            f"recording {dat} (from params.py dat_path) not found — needed to compute metrics")
    m = re.search(r"imec(\d+)", dat.name)
    probe = m.group(1) if m else "0"
    return sort.load_probe_recording(dat.parent, probe)


def analyzer_and_labels_from_phy(
    phy_dir: str | Path,
    quality_metrics: list[str],
    template_metrics: list[str],
    *,
    ref_per_ms: float = 2.0,
    analyzer_dir: str | Path | None = None,
):
    """Build (or reuse) a SortingAnalyzer for a human-curated Phy folder.

    Returns (analyzer, {unit_id: label}). The sorting is subset to labeled units
    up front, so the costly PCA/metric compute skips unsorted clusters. The
    analyzer is cached at analyzer_dir (default <phy_dir>/sglxsort_train/analyzer)
    and reused on re-runs.
    """
    import spikeinterface.extractors as se

    from . import postprocess

    phy_dir = Path(phy_dir)
    labels = labels_from_phy(phy_dir)
    if not labels:
        raise ValueError(f"no good/mua/noise labels in {phy_dir}/cluster_group.tsv")

    analyzer_dir = Path(analyzer_dir) if analyzer_dir else phy_dir / "sglxsort_train" / "analyzer"
    existing = postprocess.load_analyzer_if_complete(analyzer_dir)
    if existing is not None:
        print(f"[train-phy] reusing cached analyzer: {analyzer_dir}")
        return existing, labels

    sorting = se.read_phy(str(phy_dir))
    # Train only on labeled units; drop unsorted/blank so PCA isn't wasted on them.
    keep = [uid for uid in sorting.unit_ids if int(uid) in labels]
    sorting = sorting.select_units(keep)
    print(f"[train-phy] {phy_dir.name}: {len(keep)} labeled units "
          f"({_counts(labels)}); building analyzer at {analyzer_dir}")

    recording = _recording_for_phy(phy_dir)
    analyzer = postprocess.build_analyzer(
        recording, sorting, analyzer_dir, ref_per_ms,
        quality_metric_names=quality_metrics,
        template_metric_names=template_metrics,
    )
    return analyzer, labels


def _counts(labels: dict) -> str:
    from collections import Counter
    return ", ".join(f"{k}={v}" for k, v in sorted(Counter(labels.values()).items()))


def train_from_phy(phy_dirs, out_dir, *, ref_per_ms: float = 2.0):
    """Train a curation model from several human-curated Phy/KS folders.

    Each folder must contain cluster_group.tsv (good/mua/noise) and a params.py
    pointing at its recording. Returns the model folder (usable as a
    CurationModel.model_folder in your config).
    """
    from .curate import _DEFAULT_QUALITY_METRICS, _DEFAULT_TEMPLATE_METRICS

    pairs = []
    for d in phy_dirs:
        analyzer, labels = analyzer_and_labels_from_phy(
            d, _DEFAULT_QUALITY_METRICS, _DEFAULT_TEMPLATE_METRICS, ref_per_ms=ref_per_ms)
        pairs.append((analyzer, labels))

    # Feature columns = whatever metrics actually got computed (some SI metrics
    # emit several columns, e.g. nearest_neighbor -> nn_hit_rate/nn_miss_rate).
    a0 = pairs[0][0]
    metric_names = (list(a0.get_extension("quality_metrics").get_data().columns)
                    + list(a0.get_extension("template_metrics").get_data().columns))

    return train(pairs, metric_names, out_dir)
