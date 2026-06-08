"""Export to Phy and write a reproducibility manifest."""
from __future__ import annotations

import json
import platform
from datetime import datetime
from pathlib import Path

import yaml


def export_to_phy(analyzer, output_dir: str | Path):
    import spikeinterface.full as si

    si.export_to_phy(
        sorting_analyzer=analyzer,
        output_folder=str(output_dir),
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
    unitrefine_repos: dict,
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
    out = {"python": platform.python_version()}
    for mod in ("spikeinterface", "kilosort", "torch", "numpy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    # CUDA device, if torch is present
    try:
        import torch

        out["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        out["cuda"] = None
    return out
