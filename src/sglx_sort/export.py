"""Export to Phy and write a reproducibility manifest."""
from __future__ import annotations

import csv
import json
import platform
from datetime import datetime
from pathlib import Path

import yaml


def export_to_phy(analyzer, output_dir: str | Path, compute_pc_features: bool = False):
    """Export to Phy. compute_pc_features defaults to False: recomputing per-spike
    PC features for Phy is single-threaded and brutally slow on a big recording
    (~7 h on the HDD for MCER_009) and isn't needed for UnitRefine-based curation.
    Set True only if you want Phy's PC feature-split view."""
    import spikeinterface.full as si

    si.export_to_phy(
        sorting_analyzer=analyzer,
        output_folder=str(output_dir),
        compute_pc_features=compute_pc_features,
        copy_binary=False,
        remove_if_exists=True,
    )


def write_phy_labels(phy_dir: str | Path, results: dict) -> None:
    """Write UnitRefine predictions as cluster_*.tsv so Phy shows them as sortable
    columns (export_to_phy writes metrics but not curation labels).

    Keyed by cluster_id 0..N-1 in the analyzer's unit order — the same keying
    export_to_phy uses for the metric tsvs (verified via cluster_si_unit_ids.tsv).
    `results` is {repo_id: predictions DataFrame} from curate.apply_unitrefine.
    The last model determines the primary 'classifier_label' (matches SI's
    auto_label_units, where the last call wins). Per-model columns are added when
    more than one model is used.
    """
    phy_dir = Path(phy_dir)
    if not results or not phy_dir.exists():
        return
    repos = list(results)
    primary = results[repos[-1]]
    _write_label_tsv(phy_dir / "cluster_classifier_label.tsv",
                     "classifier_label", primary["prediction"].to_list())
    _write_label_tsv(phy_dir / "cluster_classifier_probability.tsv",
                     "classifier_probability", primary["probability"].to_list())
    if len(repos) > 1:
        for repo, df in results.items():
            tag = repo.split("/")[-1].replace("-", "_")
            _write_label_tsv(phy_dir / f"cluster_label_{tag}.tsv",
                             f"label_{tag}", df["prediction"].to_list())


def _write_label_tsv(path: Path, colname: str, values: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["cluster_id", colname])
        for cluster_id, value in enumerate(values):
            w.writerow([cluster_id, value])


def write_manifest(
    folder: str | Path,
    *,
    run_name: str,
    probe: str,
    catgt_argv: list[str] | None,
    ks4_params: dict,
    unitrefine_repos: list,
    label_counts: dict,
) -> Path:
    """Record exactly what produced this output, for reproducibility."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "run_name": run_name,
        "probe": probe,
        "catgt_command": " ".join(catgt_argv) if catgt_argv else None,
        "ks4_params": ks4_params,
        "unitrefine": unitrefine_repos,
        "label_counts": label_counts,
        "versions": _versions(),
    }
    path = folder / "manifest.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    return path


def _versions() -> dict:
    # str() everything: torch.__version__ is a TorchVersion (str subclass) that
    # yaml.safe_dump refuses to represent -> RepresenterError. Coerce to plain str.
    out = {"python": platform.python_version()}
    for mod in ("spikeinterface", "kilosort", "torch", "numpy"):
        try:
            out[mod] = str(__import__(mod).__version__)
        except Exception:
            out[mod] = None
    # CUDA device, if torch is present
    try:
        import torch

        out["cuda"] = str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None
    except Exception:
        out["cuda"] = None
    return out
