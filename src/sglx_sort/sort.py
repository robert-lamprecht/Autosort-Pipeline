"""Load a CatGT-processed probe and run Kilosort4 via SpikeInterface.

CatGT has already band-passed and common-average-referenced the data, so KS4 is
told NOT to re-CAR. (KS4's internal highpass on already-filtered data is benign,
so we leave it; double-CAR is the thing to avoid.)
"""
from __future__ import annotations

import os
from pathlib import Path

from .config import KS4Config
from .integrity import check_bin_meta, check_probe_folder


def load_probe_recording(probe_dir: str | Path, probe: str):
    """Read a CatGT per-probe output folder as a SpikeInterface recording.

    read_spikeglx pulls the 4-shank geometry straight from the .meta file. It
    parses *every* stream in the folder, so a malformed sidecar (e.g. a bad
    lf.bin) breaks the AP load too. We pre-flight the AP pair; if the full-folder
    read fails only because of a bad non-AP sidecar, we fall back to loading the
    AP stream in isolation so a corrupt LF can't block sorting+curation.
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
        checks = check_probe_folder(probe_dir)
        bad = [m for ok, m in checks.values() if not ok]
        ap_ok = ap_bin is not None and checks.get(ap_bin.name, (False, ""))[0]

        # AP is fine, a sibling stream is corrupt -> isolate AP and retry.
        if bad and ap_ok:
            iso = _isolate_ap(probe_dir, probe, ap_bin)
            if iso is not None:
                print(f"[sort] read_spikeglx failed on a bad sidecar; loading AP-only "
                      f"from {iso}\n       (skipped: {bad})")
                return se.read_spikeglx(folder_path=str(iso), stream_id=f"imec{probe}.ap")

        if bad:
            raise ValueError(
                "read_spikeglx failed and AP could not be isolated; "
                "inconsistent file(s):\n  - " + "\n  - ".join(bad)
            ) from e
        raise


def _isolate_ap(probe_dir: Path, probe: str, ap_bin: Path):
    """Hardlink just the AP .bin + .meta into a clean subdir so neo ignores other
    (possibly corrupt) streams. Hardlinks are instant and same-volume (no 100+ GB
    copy). Returns the isolated dir, or None if it couldn't be created."""
    ap_meta = ap_bin.with_suffix(".meta")
    if not ap_meta.exists():
        return None
    iso = probe_dir / "_ap_only"
    iso.mkdir(exist_ok=True)
    try:
        for src in (ap_bin, ap_meta):
            dst = iso / src.name
            if dst.exists():
                dst.unlink()
            os.link(src, dst)  # hardlink; same NTFS volume
    except OSError as err:
        print(f"[sort] could not isolate AP (hardlink failed: {err})")
        return None
    return iso


def run_kilosort4(recording, output_dir: str | Path, ks: KS4Config):
    """Run KS4 on a recording, returning the SpikeInterface sorting object.

    Resumable: if a completed KS4 run already exists in `output_dir`, it is loaded
    instead of re-sorting (sorting is the most expensive step, ~1.5 h here). Delete
    the folder to force a fresh sort, e.g. after changing KS4 params.
    """
    import spikeinterface.sorters as ss

    output_dir = Path(output_dir)
    if (output_dir / "sorter_output" / "spike_times.npy").exists():
        try:
            sorting = ss.read_sorter_folder(output_dir, register_recording=False)
            print(f"[sort] existing KS4 output found, skipping re-sort "
                  f"({len(sorting.unit_ids)} units): {output_dir}")
            return sorting
        except Exception as e:
            print(f"[sort] existing KS4 output unreadable ({type(e).__name__}: {e}); re-sorting")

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
