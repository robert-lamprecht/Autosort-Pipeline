"""Streamlit GUI for sglx-sort.

Builds the *same* YAML config the CLI consumes, then runs the pipeline — one code
path. Launch with:  streamlit run gui/app.py
"""
from __future__ import annotations

import io
from dataclasses import asdict
from pathlib import Path

import streamlit as st
import yaml

from sglx_sort.config import (
    PipelineConfig, RunSpec, CatGTConfig, KS4Config, CurationConfig, CurationModel,
)
from sglx_sort.pipeline import run_pipeline

st.set_page_config(page_title="sglx-sort", layout="centered")
st.title("sglx-sort")
st.caption("CatGT → Kilosort4 → UnitRefine. The form below writes a YAML config and runs it.")

with st.form("config"):
    st.subheader("Paths")
    npx_directory = st.text_input("Raw data directory (npx_directory)", r"D:\Rob\Mianserin\MCER_009")
    catgt_dest = st.text_input("Output destination (catgt_dest)", npx_directory)

    st.subheader("Run")
    name = st.text_input("Run name", "MCER_009")
    col1, col2 = st.columns(2)
    gate = col1.text_input("Gate", "0,5")
    trigger = col2.text_input("Trigger", "0,0")
    probes = st.text_input("Probes (comma-separated)", "0")
    regions = st.text_input("Regions (comma-separated, 1 or per-probe)", "default")

    st.subheader("CatGT")
    run_catgt = st.checkbox("Run CatGT", value=True)
    catgt_path = st.text_input("CatGT path", "CatGT")
    car_mode = st.selectbox("CAR mode", ["gbldmx", "gblcar", "loccar", "none"])
    process_lf = st.checkbox("Process LF", value=True)
    gfix = st.text_input("gfix", "0.4,0.10,0.02")
    ni_present = st.checkbox("NI stream present", value=True)

    st.subheader("Kilosort4")
    col3, col4 = st.columns(2)
    th_universal = col3.number_input("Th universal", value=8.0)
    th_learned = col4.number_input("Th learned", value=9.0)
    nblocks = col3.number_input("nblocks", value=6, step=1)
    batch_size = col4.number_input("batch_size", value=90000, step=10000)
    device = st.selectbox("device", ["cuda", "cpu", "mps"])

    st.subheader("Curation")
    run_unitrefine = st.checkbox("Run UnitRefine", value=True)
    curation_repo = st.text_input(
        "UnitRefine model repo_id", "AnoushkaJain3/UnitRefine-mice-sua-classifier"
    )

    dry_run = st.checkbox("Dry run (build commands only, don't execute)", value=True)
    submitted = st.form_submit_button("Build config & run")


def _build_config() -> PipelineConfig:
    return PipelineConfig(
        npx_directory=npx_directory,
        catgt_dest=catgt_dest,
        runs=[RunSpec(
            name=name, gate=gate, trigger=trigger,
            probes=[p.strip() for p in probes.split(",") if p.strip()],
            regions=[r.strip() for r in regions.split(",") if r.strip()],
        )],
        catgt=CatGTConfig(
            run=run_catgt, catgt_path=catgt_path, car_mode=car_mode,
            process_lf=process_lf, gfix=gfix, ni_present=ni_present,
        ),
        ks4=KS4Config(
            th_universal=th_universal, th_learned=th_learned,
            nblocks=int(nblocks), batch_size=int(batch_size), device=device,
        ),
        curation=CurationConfig(
            run_unitrefine=run_unitrefine,
            models=[CurationModel(repo_id=curation_repo)],
        ),
    )


if submitted:
    config = _build_config()
    buf = io.StringIO()
    yaml.safe_dump(asdict(config), buf, sort_keys=False)
    yaml_text = buf.getvalue()

    st.subheader("Generated config")
    st.code(yaml_text, language="yaml")
    st.download_button("Download YAML", yaml_text, file_name=f"{name}.yaml")

    try:
        config.validate()
    except ValueError as e:
        st.error(str(e))
    else:
        with st.status("Running pipeline...", expanded=True) as status:
            try:
                run_pipeline(config, dry_run=dry_run)
                status.update(label="Done", state="complete")
            except Exception as e:  # noqa: BLE001 - surface any failure to the UI
                st.exception(e)
                status.update(label="Failed", state="error")
