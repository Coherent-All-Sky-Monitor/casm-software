# Getting started

Start with a short visibility recording and make your first spectrum. Then
follow a baseline through a solar transit, or open a saved voltage dump.
The tutorials use the same Python modules as the team's analysis notebooks.

## Set the data paths

Replace placeholders such as `<vis_dir>` in commands with your own paths.
An explicit option or function argument takes precedence. For defaults,
`casm_io.site` checks `CASM_<NAME>` first, then `~/.config/casm/site.toml`.
Set `CASM_SITE_CONFIG` to read a different file. A missing value raises an
error when the example needs it.

```toml
data_root = "/path/to/data"
vis_dir = "/path/to/data/visibilities_64ant"
layout_dir = "/path/to/layouts"
voltage_dir = "/path/to/dumps"
recipe_dir = "/path/to/calibration-run"
```

Use `CASM_VIS_DIR` to select one visibility directory for a session.
Set `data_root` to the parent tree for recursive searches. For the August 23
calibration examples, `recipe_dir` must contain that run's parameters,
calibration, weights and static template. The August 20 solar example uses
a different archive. Set `CASM_RECIPE_DIR` for the example you are running.

## Open a Python session or notebook

`AntennaMapping.load()` uses `CASM_LAYOUT_CSV` if set, then
`<layout_dir>/current`. Pass the matching dated CSV for historical data.
`functional` describes wiring.
`include_in_beamforming` selects participation in weight generation. Neither
proves which weights are currently deployed. Keep the resolved layout with
each calibration product.

Use an existing layout CSV for the tutorials. From the casm-software root,
install the workspace packages and activate the environment.

```bash
uv sync --all-packages
source .venv/bin/activate
```

Select that environment's Python interpreter in your notebook. Import the
readers and plotting functions for the visibility examples.

```python
from casm_io.correlator import read_visibilities, AntennaMapping
from casm_vis_analysis import run_autocorr, run_waterfall
```

`casm_io` reads the data. `casm_vis_analysis` supplies plotting and analysis
routines. Later, `casm_calibrator` solves antenna gains and
`bf_weights_generator` builds the beamforming weights.

## Your first tutorials

1. [Read visibilities and plot spectra](guides/read-visibilities.md): choose a
   time interval, slice frequency channels, and plot auto- and cross-correlations.
2. [Read a voltage dump](guides/read-voltages.md): open a saved recording and
   select a small time interval without loading the whole file.
3. [Follow solar phase through a transit](guides/solar-phase.md): read the
   red/blue phase pattern and see what fringe stopping changes.
4. [Plot a solar waterfall](guides/solar-waterfall.md): display intensity versus
   time and frequency, with a bandpass and light curves.
5. [Watch Cyg A cross a beam](guides/check-calibration.md): interpret the rise
   and fall of visibility-derived beam power.

Each page shows an existing observation and a short example. Use local copies of the named observations to run the examples. The guides
link to the dataset descriptions and implementation references.

Keep [array shapes, units and antenna IDs](guides/contracts.md) nearby as a
reference. For development, start with the [developer guide](developer/index.md).
