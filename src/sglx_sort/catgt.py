"""Build and run CatGT commands.

CatGT is an external x86-64 binary (Windows/Linux) from Bill Karsh — there is no
pip package and no Apple Silicon build. We build its command line from config and
shell out. `build_catgt_command` is pure (no side effects) so it can be unit
tested without CatGT installed.

Assumes data saved "folder per probe" and CatGT run with -prb_fld / -out_prb_fld,
matching the SpikeGLX directory layout the downstream loader expects.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from .config import CatGTConfig, RunSpec


def _probe_arg(probes: list[str]) -> str:
    """CatGT -prb accepts a comma list or colon range; comma list is always safe."""
    return ",".join(probes)


def _car_flags(c: CatGTConfig) -> list[str]:
    mode = c.car_mode.lower()
    if mode == "none":
        return []
    if mode == "loccar":
        return [f"-loccar={c.loccar_min_um},{c.loccar_max_um}"]
    if mode in ("gblcar", "gbldmx"):
        return [f"-{mode}"]
    raise ValueError(f"unknown car_mode: {c.car_mode!r}")


def build_catgt_command(
    c: CatGTConfig,
    run: RunSpec,
    npx_directory: str,
    dest: str,
) -> list[str]:
    """Return the CatGT argv for one run (all probes processed in one call)."""
    args: list[str] = [c.catgt_path]
    args += [f"-dir={npx_directory}", f"-run={run.name}"]
    args += [f"-g={run.gate}", f"-t={run.trigger}"]
    args += [f"-prb={_probe_arg(run.probes)}"]

    # streams
    args += ["-ap"]
    if c.process_lf:
        args += ["-lf"]
    if c.ni_present:
        args += ["-ni"]

    # layout flags
    args += list(c.extra_flags)

    # filtering
    if c.ap_filter:
        args += [f"-apfilter={c.ap_filter}"]
    if c.process_lf and c.lf_filter:
        args += [f"-lffilter={c.lf_filter}"]

    # artifact removal + CAR
    if c.gfix:
        args += [f"-gfix={c.gfix}"]
    args += _car_flags(c)

    # NI extraction (once per run, only meaningful with -ni)
    if c.ni_present and c.ni_extract:
        args += c.ni_extract.split()

    args += [f"-dest={dest}"]
    return args


def catgt_probe_dir(dest: str, run: RunSpec, probe: str) -> Path:
    """Path to CatGT's per-probe output folder (contains the _tcat .ap.bin + .meta)."""
    g = run.first_gate()
    run_folder = f"catgt_{run.name}_g{g}"
    probe_folder = f"{run.name}_g{g}_imec{probe}"
    return Path(dest) / run_folder / probe_folder


def catgt_ap_bin(dest: str, run: RunSpec, probe: str) -> Path:
    g = run.first_gate()
    return catgt_probe_dir(dest, run, probe) / f"{run.name}_g{g}_tcat.imec{probe}.ap.bin"


def run_catgt(
    c: CatGTConfig,
    run: RunSpec,
    npx_directory: str,
    dest: str,
    dry_run: bool = False,
) -> list[str]:
    """Run CatGT for a run. Returns the argv that was (or would be) executed."""
    args = build_catgt_command(c, run, npx_directory, dest)
    print("[catgt] " + " ".join(args))
    if dry_run:
        return args
    subprocess.run(args, check=True)
    return args
