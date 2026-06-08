"""Tests for the SpikeGLX .bin/.meta integrity checks."""
from sglx_sort import integrity


def _write_pair(tmp_path, stem, nchan, n_samples, extra_bytes=0, meta_size=None):
    bin_path = tmp_path / f"{stem}.bin"
    meta_path = tmp_path / f"{stem}.meta"
    nbytes = nchan * 2 * n_samples + extra_bytes
    bin_path.write_bytes(b"\x00" * nbytes)
    size_line = nbytes if meta_size is None else meta_size
    meta_path.write_text(f"nSavedChans={nchan}\nfileSizeBytes={size_line}\n")
    return bin_path, meta_path


def test_good_pair(tmp_path):
    b, m = _write_pair(tmp_path, "run.imec0.ap", nchan=4, n_samples=10)
    ok, msg = integrity.check_bin_meta(b, m)
    assert ok, msg
    assert "OK" in msg


def test_not_frame_multiple(tmp_path):
    # 5 stray bytes -> not a multiple of frame size (matches the real lf.bin bug)
    b, m = _write_pair(tmp_path, "run.imec0.lf", nchan=4, n_samples=10, extra_bytes=5)
    ok, msg = integrity.check_bin_meta(b, m)
    assert not ok
    assert "multiple" in msg


def test_meta_size_mismatch(tmp_path):
    # size is a frame multiple but disagrees with meta fileSizeBytes
    b, m = _write_pair(tmp_path, "run.imec0.ap", nchan=4, n_samples=10, meta_size=999)
    ok, msg = integrity.check_bin_meta(b, m)
    assert not ok
    assert "fileSizeBytes" in msg


def test_missing_files(tmp_path):
    ok, msg = integrity.check_bin_meta(tmp_path / "nope.bin", tmp_path / "nope.meta")
    assert not ok
    assert "missing" in msg


def test_check_probe_folder_mixed(tmp_path):
    _write_pair(tmp_path, "run.imec0.ap", nchan=4, n_samples=10)            # good
    _write_pair(tmp_path, "run.imec0.lf", nchan=4, n_samples=10, extra_bytes=5)  # bad
    results = integrity.check_probe_folder(tmp_path)
    assert results["run.imec0.ap.bin"][0] is True
    assert results["run.imec0.lf.bin"][0] is False
