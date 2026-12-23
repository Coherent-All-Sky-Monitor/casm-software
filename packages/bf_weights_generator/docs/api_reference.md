# CASM Beamformer Weights Generator

Generate geometric beamformer weights for the CASM phased array at OVRO.

## Install

From the repository root:

```bash
uv sync --package bf_weights_generator --extra full
source .venv/bin/activate
```

## Generate SNAP weights

Use the [calibration and weights recipe](canonical-recipe.md) for a full build.
For geometric weights on a small grid, use the Python API with a layout CSV.

```python
from bf_weights_generator.snap_weights import Array64Config, SnapWeightsGenerator, generate_beam_grid
from bf_weights_generator.io import save_int8_weights_hdf5

# Load antenna layout
array = Array64Config.from_csv("layout.csv")
gen = SnapWeightsGenerator(array)

# Generate beams and compute weights
beams = generate_beam_grid(n_beams=8)
weights = gen.compute_int8_weights(beams)

# Save
save_int8_weights_hdf5(weights, "weights.h5")
```

## Standard Stationary Weights (13 antennas)

For a 13-antenna CSV of ENU positions (metres), without SNAP reordering:

```python
import numpy as np
from bf_weights_generator.config import ArrayConfig
from bf_weights_generator.weights import GeometricBeamformer, StationaryPointing
from bf_weights_generator.io import save_weights_hdf5

positions = np.loadtxt("positions.csv", delimiter=",")  # (13, 3) ENU, metres
bf = GeometricBeamformer(ArrayConfig(positions_enu=positions))

pointings = [
    StationaryPointing(alt_deg=90.0, az_deg=0.0, name="zenith"),
    StationaryPointing(alt_deg=60.0, az_deg=45.0, name="ne60"),
]

weights = bf.compute_stationary_weights(pointings)  # (n_beams, 13, 3072)
save_weights_hdf5(weights, "weights.h5")
```

## Reading Weight Files

```python
from bf_weights_generator.io import load_int8_weights_hdf5

weights = load_int8_weights_hdf5("weights.h5")

# Available attributes:
weights.weights_int8      # (2, n_chan, 2, n_beams, n_slots) - raw int8 data
                          # n_slots = n_snaps * n_adc (72 for current 6x12 hardware)
weights.to_complex64()    # (n_beams, n_slots, n_chan) - complex64 conversion
weights.frequencies_hz    # (n_chan,) - channel frequencies
weights.pointings         # List[StationaryPointing] - beam directions
weights.n_beams           # int - number of beams
weights.n_channels        # int - number of channels
weights.scale_factor      # float - quantization scale (127.0)
weights.shape             # tuple - weights_int8 shape
weights.freq_config       # FrequencyConfig object
weights.array_config      # Array64Config with:
#   .positions_enu        # (n_slots, 3) - ENU positions; zeros for unwired slots
#   .active_mask          # (n_slots,) bool - wired & functional & beamforming-eligible
#   .antenna_ids          # (n_slots,) int - real antenna_id; -1 for unwired (v2.0 schema)
#   .n_active             # int - number of active antennas
```

Note: the `.snap_to_ant64` attribute is present only in v1.0-schema files. Use `.antenna_ids` for v2.0 files.

## Combined Geo + Calibration Weights

```python
from bf_weights_generator.snap_weights import Array64Config, generate_combined_weights, load_calibration_weights, generate_beam_grid
from bf_weights_generator.config import FrequencyConfig
from bf_weights_generator.io import save_combined_weights_hdf5
from casm_io.correlator import AntennaMapping

# Preferred: use AntennaMapping to build Array64Config (canonical path)
ant = AntennaMapping.load("/path/to/layout.csv").with_inactive([3])
layout = Array64Config.from_antenna_mapping(ant)

# Or from a legacy CSV directly:
# layout = Array64Config.from_csv("compute_layout.csv")

cal = load_calibration_weights("delay_cal_weights/svd_weights.npz")

# Use FrequencyConfig.layout_64ant() for current (post-Jan-27-2026) band
freq_cfg = FrequencyConfig.layout_64ant()

result = generate_combined_weights(
    pointing=generate_beam_grid(n_beams=8, array_config=layout),
    array_config=layout,
    cal_weights=cal,
    freq_config=freq_cfg,
    freq_order="descending",  # required for CASM-native order
)
save_combined_weights_hdf5(result, "combined.h5")

# result.weights        -> (8, n_slots, 3072) complex64, SNAP input order
# result.flags          -> (3072,) bool, True=good channel
# result.frequencies_hz -> (3072,) float64
# result.n_good_channels -> int
```

```bash
# Legacy CLI equivalent, from the workspace root
python packages/bf_weights_generator/examples/legacy/generate_combined_weights.py \
    --compute-layout compute_layout.csv \
    --output-layout  layout.csv \
    --cal-weights    delay_cal_weights/svd_weights.npz \
    --n-beams 8 -o combined.h5
```

## Reading Combined Weight Files

```python
from bf_weights_generator.io import load_combined_weights_hdf5

result = load_combined_weights_hdf5("combined.h5")
result.weights          # (n_beams, n_slots, n_chan) complex64, one entry per SNAP slot
result.frequencies_hz   # (n_chan,)
result.flags            # (n_chan,) bool
result.pointings        # List[StationaryPointing]
result.freq_order       # "descending" or "ascending"
result.array_config     # Array64Config (compute layout)
result.output_array_config  # Array64Config (SNAP ordering)
```

## Plotting Beams

```bash
casm-bf-plotter weights.h5 --output beams.png
```

## Beam Grid Options

| Method | Example |
|--------|---------|
| Auto-spacing for N beams | `generate_beam_grid(n_beams=8)` |
| Fixed spacing | `generate_beam_grid(spacing_deg=20.0)` |
| Altitude limits | `generate_beam_grid(n_beams=8, alt_min_deg=45.0)` |

From the workspace root, use the legacy generator with a compatible layout
CSV to write a geometric grid, explicit pointings or the transit preset. Set
`functional=1` and `include_in_beamforming=1` for the inputs to include.
This script uses the legacy frequency band. Use the recipes page to select a
different band explicitly.

```bash
generator=packages/bf_weights_generator/examples/legacy/generate_snap_weights.py
python "$generator" --layout /path/to/layout.csv --output counted.h5 --n-beams 8
python "$generator" --layout /path/to/layout.csv --output spaced.h5 --spacing 20
python "$generator" --layout /path/to/layout.csv --output custom.h5 --beams '90:0,70:0,70:90,70:180'
python "$generator" --layout /path/to/layout.csv --output transit.h5 --beams transit
```

## CSV Layout Format

Two schemas are accepted by `Array64Config.from_csv` (via `AntennaMapping.load`):

**Canonical schema** (from `casm-build-layout`): columns `antenna_id`, `snap_id`, `adc`, `packet_index`, with optional `x_m`, `y_m`, `z_m`, `functional`, `include_in_beamforming`.

**Legacy schema**: columns `ant64`, `snap_A`, `adc_A`, `x_east_m`, `y_north_m`, `z_up_m`, `include_in_beamforming`, `pos_type`. Detected automatically by the presence of all four marker columns (`pos_id`, `snap_A`, `adc_A`, `ant64`); rows with `pos_type != "antenna"` are filtered out.

Use the canonical schema for new CSVs. See `casm_io` docs/antenna_mapping.md for full schema details.

## Output Format

**Shape:** `(2, n_chan, 2, n_beams, 64)`

| Axis | Meaning |
|------|---------|
| 0 | Real/Imaginary (0=real, 1=imag) |
| 1 | Channels (descending frequency, SNAP-native order) |
| 2 | Polarization: each pol's own weights on a dual-pol layout, identical without a pol column |
| 3 | Beams |
| 4 | CB antenna slot (`Array64Config.cb_slots`; `6 * snap_id + adc // 2` on the dual-pol beamformer) |

The `array_config` group stores per-SNAP-slot `packet_idx`, `cb_idx` and `pol`,
so readers can map a slot to its `(pol, cb)` cell.

Active (wired and beamforming-eligible) slots carry computed weights. Inactive slots are zero.


## Running Tests

```bash
pytest tests/ -v
```

## TODO

- Tracking beams (follow RA/Dec sources)

## License

GPL-3.0. See [LICENSE](../LICENSE).
