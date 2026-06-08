"""Load a CatGT-processed probe and run Kilosort4 via SpikeInterface.

CatGT has already band-passed and common-average-referenced the data, so KS4 is
told NOT to re-CAR. (KS4's internal highpass on already-filtered data is benign,
so we leave it; double-CAR is the thing to avoid.)
"""
from __future__ import annotations

from pathlib import Path

from .config import KS4Config
from .integrity import check_bin_meta, check_probe_folder


def load_probe_recording(probe_dir: str | Path, probe: str):
    """Read a CatGT per-probe output folder as a SpikeInterface recording.

    read_spikeglx pulls the 4-shank geometry straight from the .meta file. It
    parses *every* stream in the folder, so a malformed sidecar (e.g. a bad
    lf.bin) breaks the AP load too. We pre-flight the AP pair, and if read fails
    point at whichever file in the folder is actually inconsistent.
    """
    import spikeinterface.extractors as se

    probe_dir = Path(probe_dir)
    ap_bin = next(probe_dir.glob(f"*.imec{probe}.ap.bin"), None)
    if ap_bin is not None:
        ok, msg = check_bin_meta(ap_bin, ap_bin.with_suffix(".meta"))
        if not ok:
            raise ValueError(f"AP binary failed integrity check: {msg}")

    try:
        return se.read_spikeglx(folder_path=str(probe_dir), stream_id=f"imec{probe}.ap")
    except Exception as e:
        bad = [m for ok, m in check_probe_folder(probe_dir).values() if not ok]
        if bad:
            raise ValueError(
                "read_spikeglx failed; inconsistent file(s) in the probe folder "
                "(neo parses all streams, so a bad sidecar blocks the AP load):\n  - "
                + "\n  - ".join(bad)
            ) from e
        raise


def run_kilosort4(recording, output_dir: str | Path, ks: KS4Config):
    """Run KS4 on a recording, returning the SpikeInterface sorting object."""
    import spikeinterface.sorters as ss

    # Param names verified against kilosort 4.0.37 / spikeinterface 0.103.2 via
    # ss.get_default_sorter_params("kilosort4"). Note: the device kwarg is
    # 'torch_device' (accepts 'auto' | 'cuda' | 'cpu' | 'mps'), not 'device'.
    params = {
        "do_CAR": ks.do_CAR,
        "nblocks": ks.nblocks,
        "batch_size": ks.batch_size,
        "binning_depth": ks.binning_depth,
        "Th_universal": ks.th_universal,
        "Th_learned": ks.th_learned,
        "duplicate_spike_ms": ks.duplicate_spike_ms,
        "min_template_size": ks.min_template_size_um,
        "torch_device": ks.device,
    }

    sorting = ss.run_sorter(
        sorter_name="kilosort4",
        recording=recording,
        folder=str(output_dir),
        remove_existing_folder=True,
        verbose=True,
        **params,
    )
    return sorting
