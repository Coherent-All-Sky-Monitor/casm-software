# bf_weights_generator

Generate geometric beamformer weights or combine them with an SVD calibration to produce SNAP int8 weights.

## Install

```bash
uv sync --package bf_weights_generator
source .venv/bin/activate
```

## Quick start

Run the calibration and weights recipe with a JSON config. Set the visibility
directory, its matching layout CSV, and a UTC window around a solar transit.
Choose a reference antenna that is active in the layout.

```bash
cat > weights-config.json <<'JSON'
{
  "vis_dir": "/path/to/visibilities",
  "layout_csv": "/path/to/layout.csv",
  "ref_ant": 9,
  "source_window": ["2026-06-28T19:00:00", "2026-06-28T20:30:00"],
  "out_dir": "./weights-run",
  "tag": "example"
}
JSON
python -m bf_weights_generator.make_cal_and_weights --config weights-config.json
```

## Geometric weights

Create a pointing track using a CSV with `antenna,x,y,z` columns.

```bash
bf-weights --ra 299.868 --dec 40.734 --start-time 1782673200 \
  --duration 60 --cadence 10 --positions-file /path/to/positions.csv -o track.h5
```

Use the [tracking recipe](docs/recipes.md#track-a-source) to compute weights at
explicit timestamps and map them to coherent-beam (CB) antenna slots.

## Read and plot weights

Inspect metadata or plot beam positions from a weights HDF5 file.

```bash
casm-bf-weights /path/to/weights.h5 --info
casm-bf-plotter /path/to/weights.h5 -o beams.png
```

## Check SNAP weights

Inspect an int8 file with its output layout, or plot where a source crosses its beam grid.

```bash
casm-bf-inspect /path/to/int8_weights.h5 --layout /path/to/layout.csv
casm-bf-source-transit /path/to/int8_weights.h5 --sources sun --date 2026-06-28 -o transit.png
```

## Make the incoherent-beam mask

Build the mask that goes with a coherent-beam weights file.

```bash
python -m bf_weights_generator.ib_from_cb /path/to/weights_cb.h5 /path/to/weights_ib.h5
```

## Compare calibrations

Plot the phase after applying a calibration to a day's solar visibilities.

```bash
casm-bf-sawtooth --day 2026-06-28 --cal "reference=/path/to/cal.h5" --out ./phase-check
```

## Configuration

Set `layout_dir = "/path/to/layouts"`, `vis_dir = "/path/to/visibilities"`,
and `data_root = "/path/to/observations"` as needed in
`site.toml` (see [site.example.toml](../../site.example.toml)). The recipe uses the current layout and
`vis_dir` unless the config sets `layout_csv` and `vis_dir`. The sawtooth
command discovers observations under `data_root`.

## Documentation

- For deployment, use `casm-deploy-weights` in casm-services (`packages/casm_t2/docs/deploy-weights.md`). See the [deployment preview](docs/recipes.md#preview-deployment).
- [Calibration and weights recipe](docs/canonical-recipe.md)
- [Beam grids](docs/beam_grid.md), [SNAP int8 weights](docs/int8_weights.md), and [incoherent weights and the DADA API](docs/ib_weights.md)
- [API reference](docs/api_reference.md), [configuration](docs/array_and_frequency_config.md), and [recipes](docs/recipes.md)
