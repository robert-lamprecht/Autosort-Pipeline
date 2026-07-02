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

# run the pipeline (CatGT -> KS4 -> metrics -> UnitRefine -> export_to_phy)
sglx-sort run my_run.yaml
sglx-sort run my_run.yaml --dry-run   # print the CatGT plan without executing

# or the GUI (writes/loads the same YAML)
streamlit run gui/app.py
```

## Inspect and curate

```powershell
# open the sorted result in the SpikeInterface GUI (UnitRefine labels shown)
sglx-sort view my_run.yaml [--probe 0] [--no-traces]

# hand-label units good/mua/noise in the GUI -> writes labels.json
# (bootstraps from the current model so you only fix mistakes)
sglx-sort label my_run.yaml [--probe 0] [--no-bootstrap]
```

## Curation models

`curation.models` in the config takes either a HuggingFace UnitRefine model
(`repo_id:`) or a locally trained one (`model_folder:`). Train your own from
labelled data:

```powershell
# from human-curated Phy/KS folders (each with a cluster_group.tsv)
sglx-sort train-phy PHY_DIR [PHY_DIR ...] --out D:\models\my_model [--ref-per-ms 2.0]

# from labels.json produced by `sglx-sort label`
sglx-sort train my_run.yaml --out D:\models\my_model [--also other_run.yaml ...]

# active-learning loop: relabel low-confidence units, then retrain
sglx-sort review my_run.yaml
```

Point the config at the result:

```yaml
curation:
  models:
    - model_folder: D:\models\my_model
```

## Notes

- CatGT is not on PATH by default — set `catgt.catgt_path` to the full
  `CatGT.exe` path.
- The `run`, analyzer, and export steps are resumable: re-running skips work
  that already completed.
