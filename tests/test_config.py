"""Tests for config parsing / YAML round-trip / validation."""
import pytest

from sglx_sort.config import PipelineConfig, CatGTConfig


def test_null_subconfig_uses_defaults():
    """An explicit null catgt/ks4 must fall back to defaults, not crash."""
    cfg = PipelineConfig.from_dict({
        "npx_directory": ".",
        "catgt_dest": ".",
        "runs": [{"name": "R"}],
        "catgt": None,      # explicit null
        "ks4": None,
    })
    assert isinstance(cfg.catgt, CatGTConfig)
    assert cfg.catgt.car_mode == "gbldmx"
    cfg.validate()  # must not raise (cwd exists, one run present)


def test_missing_subconfig_uses_defaults():
    cfg = PipelineConfig.from_dict({
        "npx_directory": ".", "catgt_dest": ".", "runs": [{"name": "R"}],
    })
    assert cfg.ks4.th_universal == 8.0
    assert cfg.curation.models[0].repo_id.startswith("AnoushkaJain3/")


def test_roundtrip(tmp_path):
    cfg = PipelineConfig.from_dict({
        "npx_directory": ".", "catgt_dest": ".",
        "runs": [{"name": "R", "probes": ["0", "1"], "regions": ["cortex", "medulla"]}],
    })
    p = tmp_path / "rt.yaml"
    cfg.to_yaml(p)
    cfg2 = PipelineConfig.from_yaml(p)
    assert cfg2.runs[0].probes == ["0", "1"]
    assert cfg2.runs[0].regions == ["cortex", "medulla"]


def test_validate_catches_bad_car_mode():
    cfg = PipelineConfig.from_dict({
        "npx_directory": ".", "catgt_dest": ".", "runs": [{"name": "R"}],
        "catgt": {"car_mode": "bogus"},
    })
    with pytest.raises(ValueError, match="car_mode"):
        cfg.validate()


def test_validate_catches_region_probe_mismatch():
    cfg = PipelineConfig.from_dict({
        "npx_directory": ".", "catgt_dest": ".",
        "runs": [{"name": "R", "probes": ["0", "1"], "regions": ["a", "b", "c"]}],
    })
    with pytest.raises(ValueError, match="regions"):
        cfg.validate()
