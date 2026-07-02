"""Configuration model for the pipeline.

A single YAML file is the source of truth, consumed by both the CLI and the GUI.
This replaces the per-module argschema + createInputJson machinery from
ecephys_spike_sorting. Load with `PipelineConfig.from_yaml(path)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RunSpec:
    """One SpikeGLX run to process (mirrors the old `run_specs` rows)."""

    name: str                       # undecorated run name (CatGT -run), no g/t suffix
    gate: str = "0"                 # gate index or range, e.g. "0" or "0,5"
    trigger: str = "0,0"            # trigger range, e.g. "0,0" single, "0,400", "start,end"
    probes: list[str] = field(default_factory=lambda: ["0"])   # e.g. ["0","1","2","3"]
    regions: list[str] = field(default_factory=lambda: ["default"])  # one per probe

    def first_gate(self) -> str:
        return self.gate.split(",")[0]


@dataclass
class CatGTConfig:
    run: bool = True                # set False to (re)sort already-processed data
    catgt_path: str = "CatGT"       # path to CatGT.exe / runit.bat

    # CAR mode: "none" | "gblcar" | "gbldmx" | "loccar"
    car_mode: str = "gbldmx"
    loccar_min_um: int = 40
    loccar_max_um: int = 160

    process_lf: bool = True
    ap_filter: str = "butter,12,300,10000"   # -apfilter; "" to disable
    lf_filter: str = "butter,12,1,500"       # -lffilter; "" to disable
    gfix: str = "0.4,0.10,0.02"              # -gfix artifact removal; "" to disable

    # flags that go on every CatGT call; folder-per-probe layout requires these two
    extra_flags: list[str] = field(default_factory=lambda: ["-prb_fld", "-out_prb_fld"])

    ni_present: bool = True
    # NI edge/analog extraction (only emitted once per run, with -ni)
    ni_extract: str = (
        "-xa=0,0,0,1,3,500 -xia=0,0,1,3,3,0 "
        "-xd=0,0,-1,1,50 -xid=0,0,-1,2,1.7 -xid=0,0,-1,3,5"
    )


@dataclass
class KS4Config:
    # thresholds (KS4 defaults shown). Old pipeline used [8, 9] = [universal, learned].
    th_universal: float = 8.0
    th_learned: float = 9.0
    nblocks: int = 6                # drift blocks; 1 = rigid
    batch_size: int = 90000         # samples per batch (was 30000*3); drop if OOM
    binning_depth: float = 5.0
    duplicate_spike_ms: float = 0.25
    min_template_size_um: float = 10.0

    # CatGT already did CAR (and bandpass). Do NOT let KS4 re-CAR.
    do_CAR: bool = False
    device: str = "cuda"            # "cuda" | "cpu" | "mps"


@dataclass
class CurationModel:
    """One UnitRefine model to apply via spikeinterface.curation.auto_label_units.

    Provide exactly one of repo_id (HuggingFace) or model_folder (a locally trained
    model from `sglx-sort train`).
    """

    repo_id: str | None = None                   # HuggingFace repo, e.g. 'user/model'
    model_folder: str | None = None              # local trained-model folder
    model_name: str | None = None                # filename if repo hosts >1 model
    trusted: list[str] = field(default_factory=lambda: ["numpy.dtype"])  # skops allow-list
    label_conversion: dict | None = None         # int->str labels; None = use model_info.json

    def ident(self) -> str:
        """Stable identifier for keying results / naming output columns."""
        return self.repo_id or self.model_folder or "model"


@dataclass
class CurationConfig:
    run_unitrefine: bool = True
    # Models applied in order. Each call sets the sorting's 'classifier_label'
    # (last model wins for Phy) and we also keep a per-model 'label_<tag>' property.
    models: list[CurationModel] = field(
        default_factory=lambda: [
            CurationModel(repo_id="AnoushkaJain3/UnitRefine-mice-sua-classifier"),
        ]
    )


@dataclass
class PipelineConfig:
    # ---- required paths ----
    npx_directory: str              # raw SpikeGLX data root
    catgt_dest: str                 # output destination (CatGT writes catgt_* folders here)

    # ---- runs ----
    runs: list[RunSpec] = field(default_factory=list)

    # ---- per-stage config ----
    catgt: CatGTConfig = field(default_factory=CatGTConfig)
    ks4: KS4Config = field(default_factory=KS4Config)
    curation: CurationConfig = field(default_factory=CurationConfig)

    # region -> refractory period (ms), used for the ISI-violation quality metric
    region_ref_per_ms: dict[str, float] = field(
        default_factory=lambda: {
            "default": 2.0,
            "cortex": 2.0,
            "medulla": 1.5,
            "thalamus": 1.0,
        }
    )

    log_name: str = "pipeline_log.csv"

    # ---------- (de)serialization ----------
    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineConfig":
        data = dict(data)
        # Drop keys explicitly set to null so the dataclass default_factory applies
        # instead of being overridden with None (which would crash validate()).
        for key in ("catgt", "ks4", "curation"):
            if key in data and data[key] is None:
                del data[key]
        data["runs"] = [_build(RunSpec, r) for r in data.get("runs", [])]
        for key, klass in (("catgt", CatGTConfig), ("ks4", KS4Config)):
            if key in data and data[key] is not None:
                data[key] = _build(klass, data[key])
        if data.get("curation"):
            cur = dict(data["curation"])
            if cur.get("models") is not None:
                cur["models"] = [_build(CurationModel, m) for m in cur["models"]]
            data["curation"] = _build(CurationConfig, cur)
        return _build(cls, data)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)

    def validate(self) -> None:
        errors = []
        if not Path(self.npx_directory).exists():
            errors.append(f"npx_directory does not exist: {self.npx_directory}")
        if not self.runs:
            errors.append("no runs specified")
        for r in self.runs:
            if len(r.regions) not in (1, len(r.probes)):
                errors.append(
                    f"run '{r.name}': regions ({len(r.regions)}) must be length 1 "
                    f"or match probes ({len(r.probes)})"
                )
        valid_car = {"none", "gblcar", "gbldmx", "loccar"}
        if self.catgt.car_mode not in valid_car:
            errors.append(f"car_mode must be one of {valid_car}, got {self.catgt.car_mode!r}")
        if errors:
            raise ValueError("Invalid config:\n  - " + "\n  - ".join(errors))

    def region_for(self, run: RunSpec, probe_index: int) -> str:
        if len(run.regions) == 1:
            return run.regions[0]
        return run.regions[probe_index]


def _build(klass, data: dict[str, Any]):
    """Construct a dataclass from a dict, ignoring unknown keys (with a warning)."""
    if not is_dataclass(klass):
        return data
    known = {f.name for f in fields(klass)}
    kwargs = {k: v for k, v in data.items() if k in known}
    unknown = set(data) - known
    if unknown:
        print(f"[config] warning: ignoring unknown keys for {klass.__name__}: {sorted(unknown)}")
    return klass(**kwargs)
