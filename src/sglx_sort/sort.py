"""Load a CatGT-processed probe and run Kilosort4 via SpikeInterface.

CatGT has already band-passed and common-average-referenced the data, so KS4 is
told NOT to re-CAR. (KS4's internal highpass on already-filtered data is benign,
so we leave it; double-CAR is the thing to avoid.)
"""
from __future__ import annotations

from pathlib import Path

from .config import KS4Config


def load_probe_recording(probe_dir: str | Path, probe: str):
    """Read a CatGT per-probe output folder as a SpikeInterface recording.

    read_spikeglx pulls the 4-shank geometry straight from the .meta file.
    """
    import spikeinterface.extractors as se

    rec = se.read_spikeglx(folder_path=str(probe_dir), stream_id=f"imec{probe}.ap")
    return rec


def run_kilosort4(recording, output_dir: str | Path, ks: KS4Config):
    """Run KS4 on a recording, returning the SpikeInterface sorting object."""
    import spikeinterface.sorters as ss

    # VERIFY these keys against your installed kilosort version
    # (`ss.get_default_sorter_params("kilosort4")`). Names below match KS4 >= 4.0.
    params = {
        "do_CAR": ks.do_CAR,
        "nblocks": ks.nblocks,
        "batch_size": ks.batch_size,
        "binning_depth": ks.binning_depth,
        "Th_universal": ks.th_universal,
        "Th_learned": ks.th_learned,
        "duplicate_spike_ms": ks.duplicate_spike_ms,
        "min_template_size": ks.min_template_size_um,
    }

    sorting = ss.run_sorter(
        sorter_name="kilosort4",
        recording=recording,
        folder=str(output_dir),
        remove_existing_folder=True,
        verbose=True,
        device=ks.device,
        **params,
    )
    return sorting
