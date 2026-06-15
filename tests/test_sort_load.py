"""Tests for the AP-isolation fallback in load_probe_recording.

Only _isolate_ap is tested here (pure filesystem, no SpikeInterface needed).
The full read_spikeglx fallback path is validated against real data.
"""
from sglx_sort import sort


def test_isolate_ap_creates_hardlinks(tmp_path):
    ap_bin = tmp_path / "run_g0_tcat.imec0.ap.bin"
    ap_meta = tmp_path / "run_g0_tcat.imec0.ap.meta"
    ap_bin.write_bytes(b"\x01\x02\x03\x04")
    ap_meta.write_text("nSavedChans=2\n")
    # a corrupt sibling that must NOT be carried into the isolated dir
    (tmp_path / "run_g0_tcat.imec0.lf.bin").write_bytes(b"\x00" * 5)

    iso = sort._isolate_ap(tmp_path, "0", ap_bin)
    assert iso is not None and iso.name == "_ap_only"
    assert (iso / ap_bin.name).exists()
    assert (iso / ap_meta.name).exists()
    assert not (iso / "run_g0_tcat.imec0.lf.bin").exists()
    # hardlink shares content
    assert (iso / ap_bin.name).read_bytes() == b"\x01\x02\x03\x04"


def test_isolate_ap_rerun_is_idempotent(tmp_path):
    ap_bin = tmp_path / "r.imec0.ap.bin"
    ap_bin.write_bytes(b"\x00\x00")
    (tmp_path / "r.imec0.ap.meta").write_text("nSavedChans=1\n")
    iso1 = sort._isolate_ap(tmp_path, "0", ap_bin)
    iso2 = sort._isolate_ap(tmp_path, "0", ap_bin)  # must not raise on existing links
    assert iso1 == iso2


def test_isolate_ap_missing_meta_returns_none(tmp_path):
    ap_bin = tmp_path / "r.imec0.ap.bin"
    ap_bin.write_bytes(b"\x00\x00")
    assert sort._isolate_ap(tmp_path, "0", ap_bin) is None
