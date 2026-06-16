"""Export to Phy and write a reproducibility manifest."""
from __future__ import annotations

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
