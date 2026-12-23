# Int8 weights

## Int8StationaryWeights

`Int8StationaryWeights` is the final output container. It holds quantized weights
in the shape expected by the SNAP F-engine firmware.

### Shape

```
(2, n_chan, 2, n_beams, 64)
 |   |      |   |        |
 |   |      |   |        CB antenna slot (Array64Config.cb_slots)
 |   |      |   beam index (0..n_beams-1)
 |   |      polarization (0/1)
 |   channel index (descending frequency order)
 real=0 / imag=1
```

Weights are computed per SNAP slot (`snap_input_idx = snap_id * 12 + adc`, one
ADC input each) and then placed on the CB axes:

* **Dual-pol layout** (a `pol` column): slot `s` goes to `[pol[s], cb_ant[s]]`
  using the values from the layout. Each polarization uses its own calibration.
* **Layout without a pol column**: slot `s` goes to CB slot
  `packet_idx[s]` and both pols carry the same weights.

Unused CB slots are zero. A slot with nonzero weights outside `[0, 64)`, or two
slots on one `(pol, cb)` cell, raises.

Channels are always stored in descending frequency order (SNAP-native, high to
low). `to_int8()` flips ascending-order `CombinedWeights` on the way out so the
file is always SNAP-native.

### Quantization

Float weights are quantized as:

```
int8_value = clip(round(float_weight * scale_factor), -128, 127)
```

The default `scale_factor=127` maps components in the unit range to the
symmetric integer range from -127 to 127.

### Key methods

| Method | Returns | Notes |
|--------|---------|-------|
| `to_complex64(pol=0)` | `(n_beams, 64, n_chan)` complex64 | Float weights of one pol; shape is not the wire order |
| `n_beams` | int | |
| `n_channels` | int | |
| `shape` | tuple | `weights_int8.shape` |

---

## HDF5 quantization and DADA output scaling

| Field | CB | IB | Purpose |
|---|---:|---:|---|
| HDF5 `scale_factor` | 127 | Binary mask with weights 0 or 1 | Multiplier before rounding the CB weights to int8 |
| DADA `SCALE` | 8064 | 32 | Divisor bfcorr applies to the detected CB beam power or IB power sum |

The live header values pair with `BFCORR_BF_SCALE_FACTOR=8`. For phase-only CB
weights of magnitude 127 and active IB weights of 1, equal noise levels require
`S_cb = S_ib * (127 / bf)**2`, where `bf` is the bfcorr beamformer scale factor.
In this model, equal noise levels let IB subtraction cancel the CB noise baseline. With `bf=8`,
the formula gives 8064.5 and the live header uses the integer 8064. The resulting
CB/IB noise power ratio is approximately one.

```
CB / IB = (S_ib / S_cb) * 127**2 / (8**2 * 1)
        = (32 / 8064) * 127**2 / (8**2 * 1)
        ≈ 1.00006
```

See the [DADA header and file helpers](ib_weights.md#dada-api).

---

## HDF5 schema v2.0

Written by `save_int8_weights_hdf5`. Version 2.0 replaced the legacy
`snap_to_ant64` / `ant64_to_snap` reorder pair with `antenna_ids`.

```
/
├── weights_int8          # int8,    (2, n_chan, 2, n_beams, 64)
├── frequencies_hz        # float64, (n_chan,)  descending
├── pointings/
│   ├── alt_deg           # float64, (n_beams,)
│   ├── az_deg            # float64, (n_beams,)
│   └── names             # JSON string attribute
├── array_config/
│   ├── positions_enu     # float64, (n_slots, 3)  by snap_input_idx
│   ├── active_mask       # bool,    (n_slots,)     by snap_input_idx
│   ├── antenna_ids       # int32,   (n_slots,)     real antenna ID, -1 if unwired
│   ├── packet_idx        # int32,   (n_slots,)     raw input index, when available
│   ├── cb_idx            # int32,   (n_slots,)     CB slot, when available
│   └── pol               # int32,   (n_slots,)     polarization, when available
└── freq_config/          # FrequencyConfig attrs: n_chan, total_bw_mhz, ...

Root attributes: scale_factor, n_beams, n_channels, n_pol, n_antennas,
                 created_utc, version, format_type
```

The v1.0 reader path still loads files with `snap_to_ant64` / `ant64_to_snap`
datasets, synthesizing `antenna_ids` under the convention
`antenna_id = ant64_idx + 1`.

---

## API

### save_int8_weights_hdf5

```python
save_int8_weights_hdf5(
    weights: Int8StationaryWeights,
    filepath: str | Path,
    compression: str = "gzip",
    compression_opts: int = 4,
    overwrite: bool = False,        # must pass overwrite=True to replace
) -> None
```

Raises `FileExistsError` if the file exists and `overwrite=False`.

### load_int8_weights_hdf5

```python
load_int8_weights_hdf5(filepath: str | Path) -> Int8StationaryWeights
```

Reads both v1.0 and v2.0 schema. The returned object has the full
`array_config.antenna_ids` populated even for v1.0 files.

### load_calibration_weights

```python
load_calibration_weights(path: str) -> CalibrationWeights
```

Format is auto-detected from the file extension:
- `.h5` / `.hdf5`: HDF5 written by `casm_calibrator.save_calibration`
- `.npz`: Legacy NPZ from the original SVD pipeline. Loaded with
  `allow_pickle=False`; every key is a plain ndarray.

The returned `CalibrationWeights` always has frequencies in ascending order.
`generate_combined_weights` re-flips them to descending before applying. Do not
pre-flip cal weights before passing to `generate_combined_weights`.

### generate_combined_weights

```python
generate_combined_weights(
    pointing: StationaryPointing | List[StationaryPointing],
    array_config: Array64Config,
    cal_weights: CalibrationWeights | None = None,
    output_array_config: Array64Config | None = None,
    freq_config: FrequencyConfig | None = None,
    freq_order: str = "descending",   # REQUIRED for CASM-native order
) -> CombinedWeights
```

Returns a `CombinedWeights` object with:
- `weights`: `(n_beams, n_slots, n_chan)` complex64 in SNAP input order
- `flags`: `(n_chan,)` bool, True = good channel
- `frequencies_hz`: `(n_chan,)` float64

Call `.to_int8(scale_factor=127.0)` on the result to produce `Int8StationaryWeights`.

`output_array_config` is only needed when the calibration data was taken with a
different SNAP board assignment than the current hardware. If the layout has not
changed, leave it `None`.

### CombinedWeights.to_int8

```python
combined.to_int8(scale_factor: float = 127.0) -> Int8StationaryWeights
```

If `combined.freq_order == "ascending"`, the channel axis is flipped to
descending on output so the file is always SNAP-native.
