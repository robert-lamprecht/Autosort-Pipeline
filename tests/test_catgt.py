"""Unit tests for the CatGT command-builder (no CatGT install required)."""
from sglx_sort.config import CatGTConfig, RunSpec
from sglx_sort import catgt


def _run():
    return RunSpec(name="MCER_009", gate="0,5", trigger="0,0", probes=["0"], regions=["default"])


def test_basic_command_structure():
    cfg = CatGTConfig()
    argv = catgt.build_catgt_command(cfg, _run(), r"D:\raw", r"D:\dest")
    assert argv[0] == "CatGT"
    assert "-dir=D:\\raw" in argv
    assert "-run=MCER_009" in argv
    assert "-g=0,5" in argv
    assert "-t=0,0" in argv
    assert "-prb=0" in argv
    assert "-ap" in argv and "-lf" in argv and "-ni" in argv
    assert "-dest=D:\\dest" in argv


def test_filters_and_gfix_and_car():
    cfg = CatGTConfig()
    argv = catgt.build_catgt_command(cfg, _run(), "raw", "dest")
    assert "-apfilter=butter,12,300,10000" in argv
    assert "-lffilter=butter,12,1,500" in argv
    assert "-gfix=0.4,0.10,0.02" in argv
    assert "-gbldmx" in argv


def test_loccar_mode():
    cfg = CatGTConfig(car_mode="loccar", loccar_min_um=40, loccar_max_um=160)
    argv = catgt.build_catgt_command(cfg, _run(), "raw", "dest")
    assert "-loccar=40,160" in argv
    assert "-gbldmx" not in argv


def test_car_none_emits_nothing():
    cfg = CatGTConfig(car_mode="none")
    argv = catgt.build_catgt_command(cfg, _run(), "raw", "dest")
    assert not any(a.startswith("-gbldmx") or a.startswith("-loccar") for a in argv)


def test_disable_lf_and_ni():
    cfg = CatGTConfig(process_lf=False, ni_present=False)
    argv = catgt.build_catgt_command(cfg, _run(), "raw", "dest")
    assert "-lf" not in argv
    assert "-ni" not in argv
    assert not any(a.startswith("-lffilter") for a in argv)
    assert not any(a.startswith("-xa=") for a in argv)


def test_multi_probe_arg():
    run = RunSpec(name="R", probes=["0", "1", "2", "3"])
    argv = catgt.build_catgt_command(CatGTConfig(), run, "raw", "dest")
    assert "-prb=0,1,2,3" in argv


def test_output_paths():
    run = _run()
    pdir = catgt.catgt_probe_dir("dest", run, "0")
    assert pdir.as_posix().endswith("catgt_MCER_009_g0/MCER_009_g0_imec0")
    binp = catgt.catgt_ap_bin("dest", run, "0")
    assert binp.name == "MCER_009_g0_tcat.imec0.ap.bin"
