# casm_vis_analysis

Inspect and fringe-stop CASM visibilities, fit delays, and check beamformer weights against observed sources.

## Install

```bash
uv sync --package casm_vis_analysis
source .venv/bin/activate
```

## Quick start

List observations in a directory of correlator `.dat` files and plot
autocorrelations for one observation. Use its UTC filename prefix and a
single-polarization layout CSV matching the data.

```bash
vis_dir=/path/to/visibilities
obs=2026-06-28-19:00:00
casm-viz-data-span --data-dir "$vis_dir" --format layout_64ant
casm-autocorr --data-dir "$vis_dir" --obs "$obs" --format layout_64ant \
  --layout /path/to/layout.csv --output-dir ./autocorr
```

## Plot spectra

Make a waterfall from visibilities or a solar-transit filterbank.

```bash
casm-waterfall --data-dir "$vis_dir" --obs "$obs" --format layout_64ant \
  --layout /path/to/layout.csv --output-dir ./plots
casm-solar-waterfall /path/to/solar.fil --out-dir ./solar-plots
```

The waterfall reads only the baselines among the layout's active inputs.
See [data selection](docs/cli_reference.md#data-selection) for a time-range
read and [prepared dynamic spectra](../../docs/docs/guides/solar-waterfall.md#plot-a-prepared-array)
to plot your own samples.

## Fringe-stop and fit positions

Fringe-stop toward a known source or fit position offsets from multiple observations.

```bash
casm-fringe-stop --data-dir "$vis_dir" --obs "$obs" --format layout_64ant \
  --ref-ant 5 --source sun --output-dir ./fringe
casm-fit-positions --data-dir "$vis_dir" --format layout_64ant \
  --obs "$obs" 2026-06-28-20:00:00 --layout /path/to/layout.csv --ref-ant 5 \
  --output-dir ./position-fit
```

## Validate beam weights

Use the int8 weights file, the calibration used to build it and the matching visibility window.

```bash
casm-validate-bf-weights /path/to/int8_weights.h5 --cal-h5 /path/to/cal.h5 \
  --data-dir "$vis_dir" --time-start 2026-06-28T19:00 --time-end 2026-06-28T20:00 \
  --sources sun --output beam-validation.png
```

## Review and build layouts

Compare your current layout against the local CAsMan snapshot, preview wiring
changes, or build an explicit output CSV from positions and wiring tables.

```bash
casm-layout status --offline
casm-sync-wiring
casm-build-layout --positions /path/to/positions.csv --wiring /path/to/wiring.csv \
  --output ./layout.csv --no-dated --no-symlink
```

## Configuration

Set `layout_dir = "/path/to/layouts"` and
`data_root = "/path/to/observations"` in `site.toml` (see [site.example.toml](../../site.example.toml)).
Use the observation and layout files for your data. The layout commands also
require local CAsMan wiring inputs.

## Documentation

- [Package guide](../../docs/docs/packages/vis-analysis.md) and [CLI reference](docs/cli_reference.md)
- [Python fringe-stop example](docs/fringe_stop.md#read-and-fringe-stop-a-visibility-window), [delays](docs/delay.md), and [beam validation](docs/beam_validation.md)
- [Calibration review](docs/calibration_inspection.md), [RFI](docs/rfi.md), and [walkthroughs](docs/walkthroughs.md)
