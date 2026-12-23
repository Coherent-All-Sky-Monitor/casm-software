# Walkthrough Notebooks

Two end-to-end tutorial notebooks live in `notebooks/` with their outputs committed as the verified reference. Start here before reaching for individual APIs.

## `notebooks/casm_calibration_beamforming_walkthrough.ipynb`

Covers the complete SVD calibration and beamformer validation pipeline:

- Loading visibilities with `read_visibilities` and the time-range auto-discovery mode
- Applying an RFI mask
- Running off-source static-vis subtraction (`build_static_visibility`, `subtract_static_visibility`)
- Fringe-stopping toward the Sun (`fringe_stop`, `sign=-1`)
- Running SVD calibration (via `casm_calibration`)
- Calling `beam_power_vs_time` to verify the cal phases the array up toward multiple sources
- Validating a deployed int8 weights file with `validate_source`

## `notebooks/casm_pulsar_search_walkthrough.ipynb`

Covers the beamformed visibilities to filterbank to fold pipeline:

- Reading a beam dump from `<beam_dir>`
- Converting to SIGPROC filterbank with `casm_combine_time_contiguous_multi_beam_dump_to_sigproc.py`
- Folding with `prepfold` inside the Presto Apptainer container
- Interpreting the fold output and verifying against a known pulsar ephemeris

## Running the notebooks

```bash
source <venv>/bin/activate
cd <casm_vis_analysis>/notebooks
jupyter lab
```

The notebooks expect real data on `<data_root>`. They are not reproducible in a test environment without data. For unit testing of individual functions, use the synthetic fixtures in `tests/`.
