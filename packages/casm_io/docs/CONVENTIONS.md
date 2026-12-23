# CASM Sign & Ordering Conventions

One page of sign, ordering, and indexing rules shared by every CASM offline
package (`casm_io`, `casm_vis_analysis`, `casm_calibrator`,
`bf_weights_generator`, `casm_imaging`, `casm_offline_frb_injector`). If a
function applies a phase, orders baselines, or indexes an antenna, it must
match this page and link to it from the docstring. Every serious bug
we've had on sky (fringed images, destroyed beams) came down to a sign or
ordering mistake.

## Geometry and phase

| Quantity | Convention |
|---|---|
| Antenna positions | ENU metres, `[East, North, Up]`, origin at plank N21 element E1 |
| Source direction `s` | ENU **unit vector toward the source**: `sE = cos(alt)·sin(az)`, `sN = cos(alt)·cos(az)`, `sU = sin(alt)`; azimuth clockwise from North |
| Baseline `b` for pair `(i, j)`, `i < j` | `b = pos_j − pos_i` |
| Geometric delay | `tau = (b · s) / c`  (positive sign; `C_LIGHT_M_S` from `casm_io.constants`) |
| Point-source visibility phase | `V[i, j] = ⟨v_i · conj(v_j)⟩` carries `exp(+1j · 2π · f · tau)` |
| Fringe-stopping | multiply by `exp(sign · 1j · 2π · f · tau)` with **`sign = -1`** to flatten the phase toward the source |

Two ways to steer an image, never to be mixed:

- **Absolute steering** (`exp(sign·1j·2πf·(b·s_pix)/c)`) expects **raw**
  visibilities. Used by `casm_imaging.make_altaz_image[_fast]` and
  `image_around_source`.
- **Differential steering** (`exp(sign·1j·2πf·(b·(s_pix − s_target))/c)`)
  expects **fringe-stopped** visibilities. Used by
  `make_altaz_image_real[_fast]` and `make_phased_sum_image`.

Feeding fringe-stopped data to an absolute-steering imager applies the
geometric phase twice and produces fringes instead of a point source
(fixed July 2026; regression test:
`casm_imaging/tests/test_beamformer_steering.py`).

## Calibration

| Quantity | Convention |
|---|---|
| Gain model | `v_a = g_a · v_true`, so SVD/StEFCal on fringe-stopped `V` recovers `g` (not `conj(g)`) |
| SVD gain | `g = exp(1j · angle(U[:, 0]))`, phase-referenced so `angle(g[ref]) = 0` |
| **Beamformer weight** | **`w = conj(g)`**. The runtime beamformer computes `Σ w·v` with no internal conjugation. Regression test: `casm_calibrator/tests/test_svd.py::test_cal_round_trip_phase_aligns` |
| Applying cal to visibilities | `V_cal[i, j] = w_i · conj(w_j) · V[i, j]` = `conj(g_i) · g_j · V[i, j]` |

## Baseline ordering

Visibilities are stored as the flattened upper triangle **including the
diagonal**, ordered like `np.triu_indices(n)`: row 0 cols 0..n−1, then row 1
cols 1..n−1, … Flat index for input pair `(i, j)`, `i ≤ j`:

```
k = i·n − i·(i−1)/2 + (j − i)      # casm_io.correlator.baselines.triu_flat_index
```

`n` is the number of correlator **inputs** (`nsig` from the
`VisibilityFormat`), not the number of live antennas. When a caller needs
`V[j, i]` with `j > i`, conjugate the stored `V[i, j]`.

## Frequency

| Context | Order / value |
|---|---|
| Native SNAP / correlator files | **descending** (band top first) |
| Calibration NPZ/HDF5 (`casm_calibrator`) | ascending (`bf_weights_generator` auto-flips) |
| int8 weight HDF5 (deployed) | **descending** (native SNAP order, do not add `[::-1]`) |
| Band, data before 2026-03-27 | 468.75 to 375.03 MHz (top first) |
| Band, current (shifted 2026-03-27) | 484.375 to 390.66 MHz; `layout_64ant` and voltage stream dumps alike |
| Channel width | 125/4096 = 0.030517578125 MHz, 3072 channels |

Never hardcode band edges: take the frequency axis from
`casm_io.correlator.load_format(...)` / the file header, or from
`result.freq_mhz` for voltage dumps. The legacy constants
in `casm_io.constants` (`FREQ_TOP_MHZ = 468.75`) apply only to pre-March-2026
data.

## Input indexing and antenna layout

| Quantity | Convention |
|---|---|
| Raw SNAP input (`packet_index`) | `12 · snap_id + adc`, where snap_id is the F-engine ID (0-10) |
| Visibility index (`vis_index`) | row/col in the visibility matrix. Rebuilt array (from observation `2026-12-19-06:22:24`): `packet_index` for 0-63, `packet_index - 2` for 66-129; 64-65 and 130-131 are dropped. Pre-rebuild layouts: equal to `packet_index`. Index visibilities with `AntennaMapping.vis_index`, never `packet_index` |
| SNAP slot (`snap_input_idx`) | `snap_id · 12 + adc`; `slot_table()` has 72 rows, or (max snap_id + 1) · 12 when a snap_id is 6 or more |
| Polarization (`pol`) | ADC parity on the rebuilt array: even ADC = pol 0 (P1), odd ADC = pol 1 (P2); ADC 2j and 2j+1 are one antenna |
| Coherent-beamformer (CB) antenna slot (`cb_ant`) | dual-pol `casm_bfcorr` (CB live 2026-12-21): `6 · snap_id + adc // 2`, kept if below 64; both pols of an antenna share it. Weights axis order `[re/im][chan][pol][beam][ant]`. Pre-rebuild layouts: `packet_index` |
| Incoherent beamformer (IB) | separate `(n_chan × 132)` format indexed by raw `packet_index` |
| `antenna_id` | 1-indexed; one per physical antenna, shared by both pol rows of a dual-pol layout |

**Layout flow (CASMAN is the source of truth for positions/wiring):**

```
CASMAN DB ──casm-sync-wiring──▶ casm_wiring.csv (+ overrides CSV)
          ──casm-build-layout─▶ casm_antenna_layout_YYYY-MM-DD.csv
                                 └── `current` symlink in <layout_dir>
AntennaMapping.load(None) resolves: path > $CASM_LAYOUT_CSV > <layout_dir>/current
```

Analysis code must load positions through `AntennaMapping` (and
`AntennaMapping.get_positions()`), never from a private CSV copy or a
hardcoded array.

## Observatory coordinates

```python
from casm_io.constants import C_LIGHT_M_S, OVRO_ELEV_M, OVRO_LAT_DEG, OVRO_LON_DEG

location = (OVRO_LAT_DEG, OVRO_LON_DEG, OVRO_ELEV_M)
wavelength_m = C_LIGHT_M_S / 430e6
```

Use `OVRO_LAT_DEG`, `OVRO_LON_DEG` and `OVRO_ELEV_M` from
`casm_io.constants` for the observatory location used in coordinate transforms.

## Time

Analysis timestamps are Unix seconds (UTC). Convert to local time only for
display, and only via named zones (`zoneinfo` / astropy with
`"America/Los_Angeles"`), never a fixed UTC offset, which breaks across
DST transitions.
