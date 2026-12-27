# Recipes

## Standard production weight generation

This is the full workflow for generating calibrated int8 weights for the current
`layout_64ant` band.

```python
from bf_weights_generator.snap_weights import Array64Config, generate_combined_weights
from bf_weights_generator.config import FrequencyConfig
from bf_weights_generator.weights import generate_beam_grid_altaz
from bf_weights_generator.io import save_int8_weights_hdf5
from casm_io.correlator import AntennaMapping
from bf_weights_generator.snap_weights import load_calibration_weights

# Load layout, mark any bad antennas inactive
ant = AntennaMapping.load("/path/to/layout.csv").with_inactive([3])
array_cfg = Array64Config.from_antenna_mapping(ant)

# Current band (post-Jan-27-2026)
freq_cfg = FrequencyConfig.layout_64ant()

# Load calibration weights (HDF5 or NPZ, auto-detected)
cal = load_calibration_weights("/path/to/cal.h5")

# 4° grid covering alt 30°-90°, full azimuth (~200-300 beams depending on layout)
beams = generate_beam_grid_altaz(spacing_deg=4.0)

# Combine geometric + cal weights; freq_order="descending" is required
combined = generate_combined_weights(
    beams, array_cfg, cal, freq_config=freq_cfg, freq_order="descending",
)

# Quantize and save
weights_int8 = combined.to_int8(scale_factor=127.0)
save_int8_weights_hdf5(weights_int8, "/path/to/weights.h5", overwrite=False)
```

`Array64Config` has one row per SNAP input slot (`snap_id * 12 + adc`). Size
arrays from `len(array_cfg.positions_enu)`. `cb_idx` records the CB antenna slot
from `cb_ant`, and `pol` records the polarization when the layout specifies it.
Use `FrequencyConfig.layout_64ant()` for that format's band and
`freq_order="descending"` for native channel order.

For a layout with active inputs in both polarizations, use the same imports
and beam grid with separate calibration files for each polarization.

```python
dual_layout = Array64Config.from_antenna_mapping(
    AntennaMapping.load("/path/to/dual-pol-layout.csv"),
)
combined = generate_combined_weights(
    beams, dual_layout,
    cal_weights={0: load_calibration_weights("/path/to/cal-pol0.h5"),
                 1: load_calibration_weights("/path/to/cal-pol1.h5")},
    freq_config=freq_cfg, freq_order="descending",
)
save_int8_weights_hdf5(combined.to_int8(), "weights-dual-pol.h5")
```

A layout without a polarization column uses one calibration and copies
the resulting weights into both output polarizations. The HDF5 quantization
factor of 127 scales complex weights to int8. The DADA header `SCALE` divides
the detected power. For `BFCORR_BF_SCALE_FACTOR=8`, the live pairing is 8064
for CB and 32 for IB. See the [int8 format reference](int8_weights.md) for the
scaling rule.

## Track a source

Compute geometric weights for a fixed right ascension and declination in
degrees at two Unix timestamps. Use the same layout to place the active inputs
into CB antenna and polarization slots. Set `functional=1` and
`include_in_beamforming=1` for those inputs in the layout CSV.

```python
from bf_weights_generator.config import FrequencyConfig
from bf_weights_generator.snap_weights import Array64Config
from bf_weights_generator.weights import GeometricBeamformer, PhaseCenter
from casm_io.correlator import AntennaMapping

layout = Array64Config.from_antenna_mapping(AntennaMapping.load("/path/to/layout.csv"))
beamformer = GeometricBeamformer(layout.to_array_config(), FrequencyConfig.layout_64ant())
tracked = beamformer.compute_tracking_weights(
    PhaseCenter(299.868, 40.734), unix_times=[1782673200, 1782673260],
)
cb = tracked.to_cb(layout)
print(cb.shape)  # (beam, time, polarization, CB antenna, channel)
```

---

## B0329+54 style 512-beam grid

For pulsar transit observations, the standard workflow generates more beams with
the same 4° spacing and a custom altitude range.

```python
beams = generate_beam_grid_altaz(
    spacing_deg=4.0,
    alt_min_deg=30.0,
    alt_max_deg=90.0,
)
# typical result: ~500-600 beams for the current CASM layout
```

If you need an elliptical grid matched to the array FWHM:

```python
from bf_weights_generator.config import compute_beam_fwhm

fwhm_ew, fwhm_ns = compute_beam_fwhm(
    array_cfg.active_positions, freq_hz=450e6
)
beams = generate_beam_grid_altaz(
    spacing_ew_deg=fwhm_ew,
    spacing_ns_deg=fwhm_ns,
)
```

---

## Geometric-only weights (no calibration)

When no calibration file is available, omit the `cal_weights` argument:

```python
combined = generate_combined_weights(
    beams, array_cfg, freq_config=freq_cfg, freq_order="descending",
)
```

The returned `combined.flags` will be all-True (no channels flagged).

---

## Inspecting a weight file

```bash
casm-bf-weights weights.h5              # summary
casm-bf-weights weights.h5 --list-beams # all beam pointings
casm-bf-weights weights.h5 --beam 42   # one beam detail
```

Cross-day sawtooth check (casm-wiki `recipes.md` (d) item 1): apply one or
more cals to another day's fringe-stopped Sun window and read the residual.
One baseline per column, full band on top, residual below; `longest:N`,
`shortest:N` or an explicit target list picks the baselines. The stored
reference antenna of each cal does not matter (a per-channel global phase
cancels in `w_ref * conj(w_target)`); `--ref` sets the plot reference.

```bash
casm-bf-sawtooth --day 2026-09-16 \
    --cal new=/path/cal_new.h5 --cal deployed=/path/cal_deployed.h5 \
    --static /path/static_night.npz --baselines longest:3 --out /path/out
```

From Python:

```python
from bf_weights_generator.io import load_int8_weights_hdf5, inspect_int8_weights_file

info = inspect_int8_weights_file("weights.h5")
print(info["n_beams"], info["n_channels"], info["scale_factor"])

weights = load_int8_weights_hdf5("weights.h5")
print(weights.shape)            # (2, 3072, 2, n_beams, 64) for a full-band file
print(weights.n_beams)
print(weights.array_config.n_active)
```

---

## Preview deployment

Use `casm-deploy-weights` in casm-services (`packages/casm_t2/docs/deploy-weights.md`) to preview uploading a matched CB and IB HDF5 pair.
Set `primary_host` and `secondary_host` in `site.toml` for the intended deployment.
Make the IB file from the CB file with [`ib_from_cb`](ib_weights.md#make-the-mask-from-a-cb-file).

```bash
casm-deploy-weights /path/to/weights_cb.h5 \
  --ib-weights /path/to/weights_ib.h5 --scale 8064 --ib-scale 32 --upload --dry-run
```

Pass the [DADA output divisors](int8_weights.md#hdf5-quantization-and-dada-output-scaling)
explicitly for the live beamformer scale factor of 8.

---

## Using a different SNAP layout for calibration vs output

If the calibration was taken with a different SNAP board assignment than the
current hardware (e.g., boards were swapped between the cal obs and today):

```python
from casm_io.correlator import AntennaMapping
from bf_weights_generator.snap_weights import Array64Config

# Layout at cal time (geometric computation)
cal_ant = AntennaMapping.load("/path/to/layout_at_cal_time.csv")
cal_array = Array64Config.from_antenna_mapping(cal_ant)

# Current layout (SNAP slot ordering for output)
cur_ant = AntennaMapping.load("/path/to/current_layout.csv")
cur_array = Array64Config.from_antenna_mapping(cur_ant)

combined = generate_combined_weights(
    beams,
    array_config=cal_array,          # geometry from cal layout
    cal_weights=cal,
    output_array_config=cur_array,   # SNAP ordering from current layout
    freq_config=freq_cfg,
    freq_order="descending",
)
```

If the layout has not changed, leave `output_array_config=None`.

---

## Reading combined weights and converting to int8

```python
from bf_weights_generator.io import load_combined_weights_hdf5, save_int8_weights_hdf5

combined = load_combined_weights_hdf5("combined.h5")
# combined.weights: (n_beams, n_slots, n_chan) complex64
# combined.flags:   (n_chan,) bool
# combined.freq_order: "descending" or "ascending"

weights_int8 = combined.to_int8(scale_factor=127.0)
save_int8_weights_hdf5(weights_int8, "weights.h5", overwrite=True)
```

---

## Checking the frequency band before saving

```python
freq_cfg = FrequencyConfig.layout_64ant()
freqs = freq_cfg.get_frequencies_mhz()
print(f"Band: {freqs[-1]:.2f} - {freqs[0]:.2f} MHz")
# Band: 390.66 - 484.38 MHz  (approx, descending)
print(f"n_chan: {freq_cfg.n_chan}, chan_bw: {freq_cfg.chan_bw_mhz*1e3:.1f} kHz")
```

For the legacy `layout_32ant` band, use `FrequencyConfig()` and expect the top
edge near 468.75 MHz.
