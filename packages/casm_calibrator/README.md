# casm_calibrator

Solve per-antenna gains from CASM correlator visibilities with singular value decomposition (SVD).

## Install

```bash
uv sync --package casm_calibrator
source .venv/bin/activate
```

## Quick start

Calibrate an observation that covers a solar transit. Use its UTC filename
prefix, a single-polarization layout CSV and an active reference antenna.

```bash
casm-svd-calibrate \
  --data-dir /path/to/visibilities \
  --obs 2026-06-28-19:00:00 \
  --layout /path/to/layout.csv \
  --source sun --ref-ant 5 \
  --output cal_weights.npz
```

## Inspect the solution

Load the output NPZ to examine its antenna IDs and channel flags.

```python
import numpy as np

with np.load("cal_weights.npz") as cal:
    print(cal["ant_ids"], cal["flags"])
```

## Choose a calibration mode

The CLI solves per channel by default. The [calibration examples](docs/svd_calibration.md#run-a-calibration)
show block averaging, RFI masks and diagnostic plots. Use the Python API for
subband smoothing or to write a calibration HDF5 for beam weights.

## Configuration

If you omit `--layout`, the CLI uses `CASM_LAYOUT_CSV` or the `current` link
under `layout_dir = "/path/to/layouts"` in `site.toml` (see [site.example.toml](../../site.example.toml)).
The Python visibility reader also accepts a configured
`data_root = "/path/to/observations"` for discovery.

## Documentation

- [Package guide](../../docs/docs/packages/calibrator.md)
- [SVD reference](docs/svd_calibration.md), [calibration I/O](docs/calibration_io.md), and [workflow](docs/calibration_workflow.md)
