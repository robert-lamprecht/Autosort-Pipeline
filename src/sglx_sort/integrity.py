"""SpikeGLX .bin / .meta integrity checks.

CatGT (or a disk glitch) can leave a binary whose size doesn't match its meta.
neo then fails to parse the *folder* with a cryptic 'not a multiple of dtype
size' error — even when you only want the AP stream. These helpers catch that up
front and point at the offending file.
"""
from __future__ import annotations

from pathlib import Path


def _read_meta(meta_path: Path) -> dict:
    d = {}
    for line in meta_path.read_text().splitlines():
        line = line.strip()
        if "=" in line:
            k, v = line.split("=", 1)
            d[k.lstrip("~")] = v
    return d


def check_bin_meta(bin_path: str | Path, meta_path: str | Path) -> tuple[bool, str]:
    """Return (ok, message) for one .bin/.meta pair.

    Verifies the binary size is an exact multiple of (nSavedChans * 2 bytes) and,
    when present, matches the meta's fileSizeBytes.
    """
    bin_path, meta_path = Path(bin_path), Path(meta_path)
    if not bin_path.exists():
        return False, f"missing binary: {bin_path.name}"
    if not meta_path.exists():
        return False, f"missing meta: {meta_path.name}"

    meta = _read_meta(meta_path)
    try:
        nchan = int(meta["nSavedChans"])
    except (KeyError, ValueError):
        return False, f"{meta_path.name}: nSavedChans missing/invalid"

    frame = nchan * 2  # int16
    actual = bin_path.stat().st_size
    remainder = actual % frame
    if remainder != 0:
        return False, (
            f"{bin_path.name}: size {actual} is not a multiple of frame size "
            f"{frame} (nSavedChans={nchan}); off by {remainder} byte(s)"
        )

    meta_size = meta.get("fileSizeBytes")
    if meta_size is not None and int(meta_size) != actual:
        return False, (
            f"{bin_path.name}: size {actual} != meta fileSizeBytes {meta_size} "
            f"(off by {actual - int(meta_size)} byte(s))"
        )
    return True, f"{bin_path.name}: OK ({actual} bytes, {actual // frame} samples)"


def check_probe_folder(probe_dir: str | Path) -> dict[str, tuple[bool, str]]:
    """Check every <name>.<stream>.bin/.meta pair in a probe folder.

    Returns {stem: (ok, message)} keyed by the bin filename stem.
    """
    probe_dir = Path(probe_dir)
    results: dict[str, tuple[bool, str]] = {}
    for bin_path in sorted(probe_dir.glob("*.bin")):
        meta_path = bin_path.with_suffix(".meta")
        results[bin_path.name] = check_bin_meta(bin_path, meta_path)
    return results
