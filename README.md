# sglx-sort

A SpikeGLX-oriented spike sorting pipeline for Neuropixels 2.0 (4-shank) recordings.

```
CatGT (subprocess)  ->  read_spikeglx  ->  Kilosort4 (run_sorter)
   ->  SortingAnalyzer  ->  quality metrics  ->  UnitRefine curation  ->  export_to_phy
```

Replaces the JSON/argschema machinery of `ecephys_spike_sorting` with a single
YAML config consumed by both a CLI and a Streamlit GUI — same code path.

## Install

```powershell
# in the conda env that already has CUDA-enabled torch + kilosort
pip install -e .
# optional GUI
pip install -e .[gui]
```

CatGT is **not** a pip package — it is Bill Karsh's external binary. Set
`catgt.catgt_path` in the config to your `CatGT.exe` (or the `runit.bat`).

## Run

```powershell
# write a starter config you can edit
sglx-sort template my_run.yaml

# run the pipeline
sglx-sort run my_run.yaml

# or the GUI (writes/loads the same YAML)
streamlit run gui/app.py
```

## Status

Scaffold. The CatGT command-builder is complete and unit-tested. The
SpikeInterface / KS4 / UnitRefine calls are wired but the exact parameter and
model-repo names should be confirmed against your installed versions — search
for `# VERIFY` in `src/sglx_sort/`.
