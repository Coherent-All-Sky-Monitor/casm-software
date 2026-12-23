# Array and frequency configuration

## Array64Config

`Array64Config` holds per-SNAP-slot antenna layout indexed by SNAP input index
(`snap_input_idx = snap_id * n_adc + adc`), one ADC input per slot: 72 slots for
snap_id 0-5, 84 when a SNAP has snap_id 6 (SNAP F on the rebuilt array).

Per slot it also holds:

| Field | Meaning |
|---|---|
| `packet_idx` | raw SNAP input, `12 * snap_id + adc`; -1 if unwired |
| `cb_idx` | CB antenna slot (layout column `cb_ant`); `packet_idx` when the layout has no `cb_ant` |
| `pol` | 0/1 (layout column `pol`); `None` for a layout without a pol column |

`cb_slots` returns the CB slot per SNAP slot and `active_pols` the pols of the
active slots. On a dual-pol layout `n_active` counts inputs, two per antenna.

The class name is a legacy artefact from when the array had 64 inputs. The slot
count is not hard-coded anywhere in the current code; every allocation is sized
from `len(array_config.positions_enu)`. Do not assume 64 slots anywhere.

### Building an instance

The canonical path is `from_antenna_mapping`:

```python
from casm_io.correlator import AntennaMapping
from bf_weights_generator.snap_weights import Array64Config

ant = AntennaMapping.load()
array_cfg = Array64Config.from_antenna_mapping(ant)
```

To mark specific antennas inactive before building the config, use
`AntennaMapping.with_inactive`:

```python
ant = AntennaMapping.load("/path/to/layout.csv").with_inactive([3, 17])
array_cfg = Array64Config.from_antenna_mapping(ant)
```

`from_csv` is a thin wrapper that calls `AntennaMapping.load` internally and
accepts any layout CSV in the canonical schema.

Do not construct `Array64Config` manually from raw arrays unless you are writing
test fixtures. Manual construction bypasses the slot-ordering logic in
`AntennaMapping.slot_table`.

### Attributes

| Attribute | Shape | Description |
|-----------|-------|-------------|
| `positions_enu` | `(n_slots, 3)` float64 | ENU positions indexed by `snap_input_idx`; unwired slots are `[0, 0, 0]` |
| `active_mask` | `(n_slots,)` bool | True iff the slot is wired and included in beamforming |
| `antenna_ids` | `(n_slots,)` int32 | Real `antenna_id` at each slot, or `-1` for unwired slots |
| `pos_ids` | `List[str]` | Human-readable position labels (e.g. `"N21E1"`), `""` for unwired |
| `csv_path` | str | Provenance path from the source CSV |

### Properties

| Property | Returns | Description |
|----------|---------|-------------|
| `n_active` | int | Number of active (installed and included) slots |
| `active_indices` | `(n_active,)` ndarray | `snap_input_idx` values of active slots (NOT a sequential range) |
| `active_positions` | `(n_active, 3)` ndarray | ENU positions of active slots only |
| `active_antenna_ids` | `(n_active,)` ndarray | Real antenna IDs at active slots |

`active_indices` returns the actual `snap_input_idx` values, for example
`[0, 6, 8, 9, 13, ...]`. These index directly into the SNAP weight array; no
separate reordering step is needed.

### Gotcha: slot count vs class name

Code written before the 2026-05-17 refactor allocated `(n_beams, 64, n_chan)`
arrays in `compute_int8_weights`, `generate_combined_weights`, and the legacy
v1 reader. Any layout with `snap_input_idx >= 64` (SNAP 5, ADC 4-11) would have
triggered a silent `IndexError`. The refactored code sizes all arrays from
`len(array_config.positions_enu)`.

---

## FrequencyConfig

`FrequencyConfig` describes the 3072-channel subset of the 4096-channel voltage
system used for beamforming.

### Constructors

| Constructor | `freq_end_voltage_mhz` | When to use |
|-------------|----------------------|-------------|
| `FrequencyConfig()` | 468.75 MHz | Legacy `layout_32ant` band (pre-Jan-27-2026). Frozen for historical reproducibility. |
| `FrequencyConfig.layout_64ant()` | 484.375 + chan_bw/2 MHz | **Current band (post-Jan-27-2026). Use this for new weights.** |
| `FrequencyConfig.from_format(fmt)` | derived from `fmt.freq_top_mhz` | Pin to a specific `casm_io.VisibilityFormat` or format name string |

For new weight generation, always use `FrequencyConfig.layout_64ant()`. The
bare `FrequencyConfig()` constructor is preserved only so that weights generated
before Jan 27 2026 can be reproduced byte-for-bit.

`from_format` accepts either a `casm_io.VisibilityFormat` object or a name string
(`"layout_32ant"` or `"layout_64ant"`). It derives `freq_end_voltage_mhz` from
`fmt.freq_top_mhz + chan_bw_mhz / 2`.

### Dataclass fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `n_chan` | int | 3072 | Number of channels used for beamforming |
| `total_bw_mhz` | float | 125.0 | Total system bandwidth (MHz) |
| `total_n_chan` | int | 4096 | Total F-engine FFT length |
| `freq_end_voltage_mhz` | float | 468.75 | Upper edge of channel 0 (MHz). **Default is the legacy band.** |

### Properties and methods

| Name | Returns | Notes |
|------|---------|-------|
| `chan_bw_mhz` | float | `total_bw_mhz / total_n_chan` |
| `chan_bw_hz` | float | same, in Hz |
| `get_frequencies_mhz()` | `(n_chan,)` ndarray | Channel centers in MHz, **descending** (high to low) |
| `get_frequencies_hz()` | `(n_chan,)` ndarray | Same, in Hz |

Frequencies are always descending from `get_frequencies_mhz()` and
`get_frequencies_hz()`. This matches CASM-native order. Callers in
`casm_vis_analysis` use MHz; this package uses Hz internally. Convert at
boundaries.

### Gotcha: default band history

At some point between 2026-01-27 and the 2026-05-17 refactor, the default
`freq_end_voltage_mhz` was silently changed from 468.75 to 484.39 MHz in a
branch that was merged. This broke reproducibility of deployed weights without
any visible error. The 2026-05-17 refactor reverted the default to 468.75 and
added `FrequencyConfig.layout_64ant()` as the explicit opt-in for the current
band.
